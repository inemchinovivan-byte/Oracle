from __future__ import annotations

import json
import importlib
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

from ..pro_database import DataSourceRegistry, DatabaseEnrichmentService, MatchIngestionService, ProMatchDatabase
from ..pro_database.database import TARGET_MIN_PRO_MATCHES, DataProvider
from ..pro_database.providers import OpenDotaProvider
from ..opendota import OpenDotaClient
from ..pro_database.providers.http import HttpJsonClient, ProviderHttpConfig, ProviderHttpError
from ..pro_database.integrity_audit import DatabaseIntegrityAudit, SourceAgreementReport
from ..market.odds import OddinOddsClient, PandaScoreClient, TheOddsApiClient


SOURCE_STATUSES = {
    "not_configured",
    "connected",
    "error",
    "rate_limited",
    "unavailable",
    "partial",
    "no_key_required",
    "connected_but_limited",
}


@dataclass(frozen=True)
class SourceDescriptor:
    source_id: str
    display_name: str
    purpose: str
    required_for: str
    api_key_required: bool
    auth_type: str
    key_env_name: str | None
    setup_page_label: str
    setup_page_url: str
    docs_page_label: str
    docs_page_url: str
    free_or_paid_note: str
    expected_capabilities: list[str]
    test_query_description: str
    limitations: list[str]
    priority: int

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


@dataclass(frozen=True)
class SourceHealthResult:
    source_id: str
    status: str
    checked_at: int
    latency_ms: int
    capabilities_available: list[str] = field(default_factory=list)
    capabilities_missing: list[str] = field(default_factory=list)
    error_code: str | None = None
    error_message_ru: str | None = None
    raw_error_sanitized: str | None = None
    next_action_ru: str | None = None
    key_mask: str | None = None
    rate_limit_info: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


@dataclass(frozen=True)
class TestDataCollectionResult:
    started_at: int
    finished_at: int
    sources_used: list[str]
    matches_discovered: int
    matches_loaded: int
    matches_normalized: int
    matches_saved: int
    duplicates: int
    failed_matches: int
    eligible_for_training: int
    not_eligible_for_training: int
    source_conflicts: int
    missing_roles_count: int
    missing_lanes_count: int
    missing_market_count: int
    average_data_quality: float
    critical_warnings: list[str]
    next_actions: list[str]
    stopped_reason: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class SourceConnectionCatalog:
    def __init__(self) -> None:
        self._sources = _build_catalog()

    def all(self) -> list[SourceDescriptor]:
        return sorted(self._sources.values(), key=lambda item: item.priority)

    def get(self, source_id: str) -> SourceDescriptor:
        if source_id not in self._sources:
            raise ValueError(f"Неизвестный источник данных: {source_id}")
        return self._sources[source_id]

    def to_dict(self) -> list[dict[str, Any]]:
        return [source.to_dict() for source in self.all()]


class SourceCredentialStore:
    def __init__(self, path: str | Path | None = None) -> None:
        default_path = Path.home() / "Library" / "Application Support" / "Oracle Dota" / "source_credentials.json"
        self.path = Path(path or os.environ.get("ORACLE_DOTA_SOURCE_SETTINGS", default_path))

    def save_secret(self, source_id: str, key_name: str, value: str | None) -> None:
        data = self._load()
        entry = data.setdefault(source_id, {})
        clean = normalize_credential_value(key_name, value)
        if clean:
            entry[key_name] = clean
        else:
            entry.pop(key_name, None)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_secret(self, source_id: str, key_name: str | None) -> str | None:
        if not key_name:
            return None
        local_value = normalize_credential_value(key_name, (self._load().get(source_id) or {}).get(key_name))
        if local_value:
            return local_value
        return normalize_credential_value(key_name, os.environ.get(key_name, "")) or None

    def key_mask(self, source_id: str, key_name: str | None) -> str | None:
        return mask_secret(self.get_secret(source_id, key_name))

    def source_masks(self, catalog: SourceConnectionCatalog) -> dict[str, str | None]:
        return {source.source_id: self.key_mask(source.source_id, source.key_env_name) for source in catalog.all()}

    def _load(self) -> dict[str, dict[str, str]]:
        if not self.path.exists():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return payload if isinstance(payload, dict) else {}


class SourceCapabilityChecker:
    def missing(self, descriptor: SourceDescriptor, available: list[str]) -> list[str]:
        available_set = set(available)
        return [item for item in descriptor.expected_capabilities if item not in available_set]


class SourceSetupGuide:
    def __init__(self, catalog: SourceConnectionCatalog | None = None) -> None:
        self.catalog = catalog or SourceConnectionCatalog()

    def guide(self, source_id: str) -> dict[str, Any]:
        source = self.catalog.get(source_id)
        steps = {
            "opendota": [
                "OpenDota может работать без ключа, но ключ помогает с лимитами.",
                "Откройте страницу API keys, войдите и скопируйте ключ.",
                "Вставьте ключ в карточку OpenDota и нажмите «Проверить подключение».",
            ],
            "stratz": [
                "Откройте STRATZ API, войдите в аккаунт и найдите My Tokens.",
                "Скопируйте token, вставьте его в поле STRATZ API key.",
                "Нажмите «Проверить подключение». Ошибка 429 означает лимит запросов.",
            ],
            "pandascore": [
                "Откройте PandaScore Dashboard и найдите Access Token.",
                "Вставьте token в поле PandaScore API key и проверьте подключение.",
                "PandaScore используется для live/upcoming матчей и сверки команд; публичный API не является основным betting odds feed.",
            ],
            "oddin_gg": [
                "Запросите у Oddin.gg B2B доступ к odds feed для Dota 2.",
                "Вставьте token или строку вида endpoint=https://... token=...",
                "Если endpoint не указан, приложение сохранит ключ, но честно покажет, что odds feed ещё не готов.",
            ],
            "datdota": [
                "Укажите стабильный endpoint DatDota, если он доступен в вашей конфигурации.",
                "Проверка ожидает pro stats, hero stats, draft stats и patch meta.",
            ],
            "valve_steam": [
                "Откройте Steam Web API key, войдите и создайте ключ.",
                "Вставьте STEAM_API_KEY и проверьте минимальный запрос.",
            ],
            "the_odds_api": [
                "Откройте The Odds API Dashboard, создайте API key.",
                "После проверки приложение отдельно покажет, доступны ли Dota 2 markets.",
            ],
        }.get(source_id, ["Откройте страницу источника, получите ключ и проверьте подключение."])
        return {
            "source": source.to_dict(),
            "steps": steps,
            "what_to_copy": source.key_env_name or "Ключ не обязателен.",
            "where_to_paste": f"Карточка «{source.display_name}» в разделе «Источники данных».",
            "how_to_verify": "Нажмите «Проверить подключение» или «Проверить все».",
        }


class SourceHealthChecker:
    def __init__(self, catalog: SourceConnectionCatalog | None = None, credential_store: SourceCredentialStore | None = None) -> None:
        self.catalog = catalog or SourceConnectionCatalog()
        self.credential_store = credential_store or SourceCredentialStore()
        self.capabilities = SourceCapabilityChecker()

    def check(self, source_id: str) -> SourceHealthResult:
        source = self.catalog.get(source_id)
        started = time.perf_counter()
        checked_at = int(time.time())
        key = self.credential_store.get_secret(source_id, source.key_env_name)
        key_mask = mask_secret(key)
        if source.api_key_required and not key:
            return self._result(source, "not_configured", started, checked_at, [], "Ключ не сохранен.", "Получите ключ и вставьте его в карточку источника.", key_mask)
        try:
            available = self._check_source(source, key)
        except ProviderHttpError as exc:
            status = "rate_limited" if exc.status_code == 429 else "error"
            return self._result(source, status, started, checked_at, [], _http_error_message(status, source.display_name, exc), _next_action_for_http(status, source.source_id), key_mask, exc)
        except (OSError, RuntimeError, ValueError) as exc:
            return self._result(source, "unavailable" if source_id == "datdota" else "error", started, checked_at, [], f"{source.display_name}: {exc}", "Проверьте ключ, тариф или доступность источника.", key_mask, exc)
        missing = self.capabilities.missing(source, available)
        if missing and source_id in {"pandascore", "the_odds_api", "opendota", "oddin_gg"}:
            status = "connected_but_limited"
        elif missing:
            status = "partial"
        else:
            status = "connected"
        if source_id == "opendota" and not key and status == "connected":
            status = "no_key_required"
        return SourceHealthResult(
            source_id=source.source_id,
            status=status,
            checked_at=checked_at,
            latency_ms=_latency_ms(started),
            capabilities_available=available,
            capabilities_missing=missing,
            error_message_ru=None,
            raw_error_sanitized=None,
            next_action_ru="Источник можно использовать." if status in {"connected", "no_key_required"} else "Источник работает, но не дает все нужные поля.",
            key_mask=key_mask,
        )

    def check_all(self) -> list[SourceHealthResult]:
        return [self.check(source.source_id) for source in self.catalog.all()]

    def _check_source(self, source: SourceDescriptor, key: str | None) -> list[str]:
        if source.source_id == "opendota":
            provider = OpenDotaProvider()
            rows = provider.fetch_recent_pro_matches(limit=1)
            if rows:
                provider.fetch_match_details(rows[0].get("match_id"))
            return ["pro_match_discovery", "match_details", "picks_bans", "players", "basic_match_stats", "replay_parsed_data_if_available"]
        if source.source_id == "the_odds_api":
            query = urlencode({"apiKey": key or ""})
            sports = HttpJsonClient(ProviderHttpConfig(timeout_seconds=20, retries=2)).get(f"https://api.the-odds-api.com/v4/sports/?{query}")
            text = json.dumps(sports, ensure_ascii=False).lower()
            available = ["odds", "bookmaker_count", "market_probability", "market_movement", "timestamped_market_snapshot"]
            return available if "dota" in text else ["bookmaker_count", "market_probability"]
        if source.source_id == "pandascore":
            rows = PandaScoreClient(key or "").fetch_dota_matches("running", limit=1)
            if not rows:
                rows = PandaScoreClient(key or "").fetch_dota_matches("upcoming", limit=1)
            return ["live_match_discovery", "upcoming_match_discovery", "team_matching"] if rows else ["upcoming_match_discovery"]
        if source.source_id == "oddin_gg":
            endpoint = self.credential_store.get_secret("oddin_gg", "ODDIN_API_URL")
            if not endpoint:
                return ["odds_feed_contract", "dota2_market_coverage"]
            snapshot = OddinOddsClient(key or "", endpoint).fetch_events()
            return ["odds_feed_contract", "dota2_market_coverage", "odds", "bookmaker_count", "market_probability", "timestamped_market_snapshot"] if snapshot else ["odds_feed_contract", "dota2_market_coverage"]
        if source.source_id == "valve_steam":
            HttpJsonClient(ProviderHttpConfig(timeout_seconds=20, retries=2)).get(f"https://api.steampowered.com/ISteamWebAPIUtil/GetSupportedAPIList/v1/?key={key}")
            return ["official_match_details"]
        return []

    def _result(
        self,
        source: SourceDescriptor,
        status: str,
        started: float,
        checked_at: int,
        available: list[str],
        message: str,
        next_action: str,
        key_mask: str | None,
        raw_error: Exception | None = None,
    ) -> SourceHealthResult:
        return SourceHealthResult(
            source_id=source.source_id,
            status=status,
            checked_at=checked_at,
            latency_ms=_latency_ms(started),
            capabilities_available=available,
            capabilities_missing=self.capabilities.missing(source, available),
            error_code=status,
            error_message_ru=message,
            raw_error_sanitized=sanitize_text(str(raw_error or message)),
            next_action_ru=next_action,
            key_mask=key_mask,
            rate_limit_info="Лимит запросов превышен. Подождите или проверьте тариф." if status == "rate_limited" else None,
        )


class SourceConnectionAudit:
    def audit(self, database_status: dict[str, Any], health_results: list[SourceHealthResult] | None = None) -> dict[str, Any]:
        total = int(database_status.get("total_matches") or 0)
        eligible = int(database_status.get("eligible_for_training") or 0)
        health_results = health_results or []
        missing_sources = [item.source_id for item in health_results if item.status in {"not_configured", "error", "unavailable", "rate_limited"}]
        warnings = list(database_status.get("warnings") or [])
        blockers: list[str] = []
        if total < TARGET_MIN_PRO_MATCHES:
            blockers.append(f"Собрано {total} матчей из минимальной цели {TARGET_MIN_PRO_MATCHES}.")
        if eligible < max(1000, int(total * 0.7)) and total:
            warnings.append("Слишком мало матчей пригодно для обучения.")
        if database_status.get("enrichment_ready") is False:
            warnings.append("База достаточная по размеру, но неполная по ролям/линиям; точность live-прогноза ограничена.")
        if missing_sources:
            warnings.append("Часть источников не подключена или недоступна: " + ", ".join(missing_sources))
        critical = bool(database_status.get("critical_errors"))
        ready = not blockers and not missing_sources and not critical and database_status.get("enrichment_ready") is not False
        if critical:
            readiness = "broken"
        elif ready:
            readiness = "production_candidate"
        elif total:
            readiness = "demo_only" if total < TARGET_MIN_PRO_MATCHES else "data_collecting"
        else:
            readiness = "not_ready"
        return {
            "connection_readiness": readiness,
            "database_ready": ready,
            "target_min": TARGET_MIN_PRO_MATCHES,
            "total_matches": total,
            "eligible_for_training": eligible,
            "blockers": blockers,
            "warnings": warnings,
            "next_actions": _next_actions_for_audit(total, missing_sources, blockers, database_status.get("enrichment_ready")),
        }


class SourceConnectionManager:
    def __init__(self, database_root: str | Path, credential_path: str | Path | None = None) -> None:
        self.catalog = SourceConnectionCatalog()
        self.credential_store = SourceCredentialStore(credential_path)
        self.health_checker = SourceHealthChecker(self.catalog, self.credential_store)
        self.setup_guide = SourceSetupGuide(self.catalog)
        self.connection_audit = SourceConnectionAudit()
        self.database_root = Path(database_root)
        self.last_audit_path = self.database_root / "integrity_audit_latest.json"
        self.last_collection_path = self.database_root / "test_collection_latest.json"

    def sources_payload(self) -> dict[str, Any]:
        masks = self.credential_store.source_masks(self.catalog)
        return {
            "sources": [{**source.to_dict(), "key_mask": masks.get(source.source_id)} for source in self.catalog.all()],
            "statuses": list(SOURCE_STATUSES),
        }

    def save_key(self, source_id: str, value: str | None) -> dict[str, Any]:
        source = self.catalog.get(source_id)
        if source_id == "oddin_gg":
            parsed = parse_oddin_credential(value)
            if parsed.get("token"):
                self.credential_store.save_secret(source_id, "ODDIN_API_KEY", parsed.get("token"))
            if parsed.get("endpoint"):
                self.credential_store.save_secret(source_id, "ODDIN_API_URL", parsed.get("endpoint"))
            saved = bool(parsed.get("token") or parsed.get("endpoint"))
            return {
                "source_id": source_id,
                "saved": saved,
                "key_mask": self.credential_store.key_mask(source_id, "ODDIN_API_KEY"),
                "message": "Oddin сохранен. Для полной проверки нужны token и endpoint odds feed." if saved else "Введите token или endpoint=https://... token=...",
            }
        key_name = "DATDOTA_BASE_URL" if source_id == "datdota" else source.key_env_name
        if not key_name:
            return {"source_id": source_id, "saved": False, "message": "Для этого источника ключ не обязателен."}
        self.credential_store.save_secret(source_id, key_name, value)
        return {"source_id": source_id, "saved": True, "key_mask": self.credential_store.key_mask(source_id, key_name)}

    def check_source(self, source_id: str) -> dict[str, Any]:
        return self.health_checker.check(source_id).to_dict()

    def check_all(self) -> dict[str, Any]:
        return {"sources": [item.to_dict() for item in self.health_checker.check_all()]}

    def setup_payload(self, source_id: str) -> dict[str, Any]:
        return self.setup_guide.guide(source_id)

    def database_status_payload(self) -> dict[str, Any]:
        database = self._database()
        status = database.status_fast()
        health = self._configured_health_snapshot()
        status["source_health"] = [item.to_dict() for item in health]
        status["connection_readiness"] = self.connection_audit.audit(status, health)
        latest_integrity = self.latest_integrity_audit()
        latest_total = (((latest_integrity or {}).get("checks") or {}).get("size") or {}).get("total_matches")
        expected_audit_total = status.get("eligible_for_training") or status.get("total_matches")
        status["database_integrity_status"] = latest_integrity if latest_total in {None, expected_audit_total} else {
            "status": "stale",
            "message": "Последний полный аудит устарел относительно текущей базы. Запустите проверку заново.",
            "previous_total_matches": latest_total,
            "current_total_matches": expected_audit_total,
        }
        status["last_test_collection_result"] = self.latest_test_collection()
        status["next_recommended_action"] = status["connection_readiness"]["next_actions"][0] if status["connection_readiness"]["next_actions"] else "Можно обновлять базу и запускать обучение."
        return status

    def test_collection(self, limit: int = 20) -> dict[str, Any]:
        started = int(time.time())
        database = self._database()
        providers = self._configured_providers(limit)
        if not providers:
            result = TestDataCollectionResult(started, int(time.time()), [], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, ["Нет discovery provider."], ["Подключите OpenDota или другой источник pro matches."], "no_discovery_provider")
            return self._save_collection(result)
        ingestion = MatchIngestionService(database)
        progress = ingestion.ingest(providers)
        status = database.status_fast()
        matches = database.training.load_all()
        missing_roles = sum(1 for match in matches for player in match.players if not player.role)
        missing_lanes = sum(1 for match in matches for player in match.players if not player.lane)
        market_missing = len(matches)
        source_conflicts = sum(len(match.source_conflicts) for match in matches)
        source_errors = progress.get("source_errors") or {}
        result = TestDataCollectionResult(
            started_at=started,
            finished_at=int(time.time()),
            sources_used=[provider.name for provider in providers],
            matches_discovered=int((getattr(providers[0], "last_progress", {}) or {}).get("получено_match_ids", progress.get("added_or_updated", 0))),
            matches_loaded=int((getattr(providers[0], "last_progress", {}) or {}).get("загружено_деталей", progress.get("added_or_updated", 0))),
            matches_normalized=int(progress.get("added_or_updated", 0)),
            matches_saved=int(progress.get("added_or_updated", 0)),
            duplicates=int(progress.get("duplicates", 0)),
            failed_matches=len(source_errors),
            eligible_for_training=int(status.get("eligible_for_training", 0) or 0),
            not_eligible_for_training=int(status.get("excluded_from_training", 0) or 0),
            source_conflicts=source_conflicts,
            missing_roles_count=missing_roles,
            missing_lanes_count=missing_lanes,
            missing_market_count=market_missing,
            average_data_quality=sum(match.data_quality_score for match in matches) / max(1, len(matches)),
            critical_warnings=list(status.get("warnings") or []),
            next_actions=_collection_next_actions(status, source_errors),
            stopped_reason=_stopped_reason(limit, progress, source_errors),
        )
        return self._save_collection(result)

    def integrity_audit(self) -> dict[str, Any]:
        database = self._database()
        audit = DatabaseIntegrityAudit(database).run()
        self.last_audit_path.parent.mkdir(parents=True, exist_ok=True)
        self.last_audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        return audit

    def enrich_database(self, limit: int | None = None) -> dict[str, Any]:
        result = DatabaseEnrichmentService(self._database()).enrich_from_local_raw(limit)
        result["database_status"] = self.database_status_payload()
        return result

    def latest_integrity_audit(self) -> dict[str, Any] | None:
        return _read_json_file(self.last_audit_path)

    def source_agreement(self) -> dict[str, Any]:
        return SourceAgreementReport(self._database().matches()).run()

    def latest_test_collection(self) -> dict[str, Any] | None:
        return _read_json_file(self.last_collection_path)

    def diagnostic_report(self, report_format: str = "json") -> dict[str, Any]:
        status = self.database_status_payload()
        health = _safe_call(lambda: self.health_checker.check_all(), [])
        if health:
            status["source_health"] = [item.to_dict() for item in health]
            status["connection_readiness"] = self.connection_audit.audit(status, health)
        integrity = self.latest_integrity_audit() or self.integrity_audit()
        agreement = self.source_agreement()
        payload = sanitize_payload({
            "app_version": "OracleDota/0.1",
            "source_statuses": status.get("source_health", []),
            "key_masks": self._all_key_masks(),
            "database_status": status,
            "integrity_audit": integrity,
            "source_agreement": agreement,
            "backtest_readiness": integrity.get("backtest_readiness", {}),
            "next_actions": status.get("connection_readiness", {}).get("next_actions", []),
        })
        if report_format == "markdown":
            return {"format": "markdown", "content": _diagnostic_markdown(payload)}
        return {"format": "json", "content": json.dumps(payload, ensure_ascii=False, indent=2)}

    def collection_audit(self) -> dict[str, Any]:
        started = int(time.time())
        database = self._database()
        status = database.status_fast()
        latest_integrity = self.latest_integrity_audit()
        latest_collection = self.latest_test_collection()
        health = self._configured_health_snapshot()
        sample = _safe_call(lambda: database.training.load_sample(500), [])
        stages = _collection_pipeline_stages(status, health, latest_integrity, latest_collection, sample, self.database_root)
        summary = _collection_audit_summary(stages)
        return {
            "started_at": started,
            "finished_at": int(time.time()),
            "overall_status": summary["overall_status"],
            "summary": summary,
            "database": {
                "total_matches": status.get("total_matches", 0),
                "processed_matches": status.get("processed_matches", 0),
                "raw_matches": status.get("raw_matches", 0),
                "eligible_for_training": status.get("eligible_for_training", 0),
                "excluded_from_training": status.get("excluded_from_training", 0),
                "enrichment_coverage": status.get("enrichment_coverage", {}),
                "warnings": status.get("warnings", []),
            },
            "stages": stages,
            "next_actions": _collection_audit_next_actions(stages),
        }

    def live_source_probe(self) -> dict[str, Any]:
        started = int(time.time())
        probes = [
            self._probe_opendota_live(),
            self._probe_opendota_historical_details(),
            self._probe_pandascore_matches(),
            self._probe_the_odds_api_market(),
            self._probe_oddin_market(),
        ]
        summary = _probe_summary(probes)
        return {
            "started_at": started,
            "finished_at": int(time.time()),
            "overall_status": summary["overall_status"],
            "summary": summary,
            "probes": probes,
            "next_actions": _probe_next_actions(probes),
        }

    def self_test(self) -> dict[str, Any]:
        started = int(time.time())
        checks: list[dict[str, Any]] = []
        database = self._database()
        matches = _safe_call(lambda: database.training.load_sample(500), [])
        rejected_matches = _safe_call(lambda: database.rejected.load_sample(200), [])
        status = _safe_call(lambda: database.status_fast(), {"total_matches": 0, "warnings": ["Статус базы не получен."]})
        checks.append(_check("Каталог источников", "Все описания источников загружаются", len(self.catalog.all()) >= 5, f"Источников в каталоге: {len(self.catalog.all())}.", "Каталог должен содержать OpenDota, PandaScore, Steam, Oddin.gg и запасной odds provider."))
        checks.append(_check("Хранилище ключей", "Локальные настройки доступны", self.credential_store.path.parent.exists() or _can_create_directory(self.credential_store.path.parent), f"Файл настроек: {self.credential_store.path}.", "Проверьте права на папку Application Support."))
        checks.extend(self._self_test_runtime())
        checks.extend(self._self_test_prediction_stack())
        checks.extend(self._self_test_sources())
        total = int(status.get("total_matches") or 0)
        eligible = int(status.get("eligible_for_training") or 0)
        excluded = int(status.get("excluded_from_training") or 0)
        checks.append(_check("База матчей", "База не пустая", total > 0, f"Всего матчей: {total}.", "Запустите обновление базы или тестовый сбор данных."))
        checks.append(_check("База матчей", "Минимальный размер для production", total >= TARGET_MIN_PRO_MATCHES, f"Собрано {total} из {TARGET_MIN_PRO_MATCHES}.", "Доберите минимум 10 000 pro-матчей, лучше 25 000+."))
        checks.append(_check("Обучающий датасет", "Доля пригодных матчей", total > 0 and eligible / max(1, total) >= 0.7, f"Пригодно: {eligible}, исключено: {excluded}, доля: {eligible / max(1, total):.1%}.", "Посмотрите причины исключений: обычно не хватает игроков, полного драфта, winner/start_time или ролей."))
        checks.extend(self._self_test_match_quality(matches, sample_size=len(matches)))
        integrity = self.latest_integrity_audit() or {"status": "not_run", "critical_errors": [], "warnings": ["Полный аудит еще не запускался."], "total_score": 0}
        latest_total = (((integrity or {}).get("checks") or {}).get("size") or {}).get("total_matches")
        expected_total = status.get("eligible_for_training") or status.get("total_matches")
        integrity_fresh = latest_total in {None, expected_total}
        checks.append(_check("Integrity audit", "Свежий аудит базы доступен", integrity.get("status") not in {"error", "broken", "not_run"} and integrity_fresh, f"Статус аудита: {integrity.get('status')}, балл: {integrity.get('total_score')}, матчей: {latest_total or 'не указано'}.", "Запустите глубокий аудит базы отдельно; быстрый тест не должен зависать на полной базе."))
        checks.append(_check("Integrity audit", "Нет критических ошибок", not integrity.get("critical_errors"), "; ".join(integrity.get("critical_errors") or ["Критических ошибок нет."]), "Исправьте дубли, невозможные драфты или неверных победителей."))
        agreement = _safe_call(lambda: self.source_agreement(), {"conflicts_count": 0, "summary": "Отчет не запустился."})
        checks.append(_check("Согласованность источников", "Конфликты источников контролируются", int(agreement.get("conflicts_count") or 0) == 0, agreement.get("summary", ""), "Проверьте SourceAgreementReport и вручную подтвердите конфликтные поля."))
        test_collection = self.latest_test_collection()
        checks.append(_check("Тестовый сбор", "Есть последний результат тестового сбора", bool(test_collection), _test_collection_summary(test_collection), "Нажмите «Проверить сбор данных», чтобы получить свежий controlled test."))
        summary = _self_test_summary(checks)
        return {
            "started_at": started,
            "finished_at": int(time.time()),
            "overall_status": summary["overall_status"],
            "summary": summary,
            "database": {
                "total_matches": total,
                "eligible_for_training": eligible,
                "excluded_from_training": excluded,
                "target_min_matches": TARGET_MIN_PRO_MATCHES,
                "warnings": status.get("warnings", []),
                "top_exclusion_reasons": _top_exclusion_reasons(rejected_matches),
                "top_missing_fields": _top_missing_fields(matches),
            },
            "checks": checks,
            "next_actions": _self_test_next_actions(checks, total, eligible, excluded),
        }

    def _self_test_sources(self) -> list[dict[str, Any]]:
        checks: list[dict[str, Any]] = []
        health_results = _safe_call(lambda: self.health_checker.check_all(), [])
        if not health_results:
            return [_check("Источники данных", "Health check источников", False, "Не удалось проверить источники.", "Проверьте интернет, ключи и API-лимиты.")]
        for result in health_results:
            ok = result.status in {"connected", "no_key_required", "connected_but_limited", "partial"}
            optional_unavailable = result.source_id == "datdota" and result.status in {"not_configured", "unavailable", "error"}
            warning = result.status in {"connected_but_limited", "partial"} or optional_unavailable
            checks.append(
                {
                    "area": "Источники данных",
                    "name": result.source_id,
                    "status": "warning" if warning else "ok" if ok else "fail",
                    "details": "DATDota не настроен. Источник пропущен. Основной сбор продолжится через OpenDota/STRATZ." if optional_unavailable else _source_health_summary(result),
                    "next_action": "" if optional_unavailable else result.next_action_ru or "Проверьте ключ и доступность источника.",
                }
            )
        return checks

    def _self_test_match_quality(self, matches: list[Any], sample_size: int | None = None) -> list[dict[str, Any]]:
        total = len(matches)
        full_draft = sum(_match_has_full_draft(match) for match in matches)
        with_players = sum(len(getattr(match, "players", []) or []) >= 10 for match in matches)
        with_roles = sum(_match_confirmed_roles(match) >= 10 for match in matches)
        with_lanes = sum(_match_confirmed_lanes(match) >= 10 for match in matches)
        with_market = sum(bool(getattr(match, "data_quality_report", {}) and getattr(match, "data_quality_report", {}).get("market")) for match in matches)
        return [
            _ratio_check("Полнота матчей", f"Полный драфт в sample {sample_size or total}", full_draft, total, 0.8, "Подключите источник picks/bans и повторите сбор details."),
            _ratio_check("Полнота матчей", f"10 игроков в sample {sample_size or total}", with_players, total, 0.8, "Нужны match details с полным списком игроков."),
            _ratio_check("Роли и линии", f"Подтвержденные роли в sample {sample_size or total}", with_roles, total, 0.5, "Подключите STRATZ и/или повторите обогащение ролей."),
            _ratio_check("Роли и линии", f"Подтвержденные линии в sample {sample_size or total}", with_lanes, total, 0.5, "Нужны lane fields из STRATZ/OpenDota parsed data."),
            _ratio_check("Рынок", f"Матчи с коэффициентами в sample {sample_size or total}", with_market, total, 0.2, "Подключите odds provider или используйте ручной ввод рынка."),
        ]

    def _self_test_runtime(self) -> list[dict[str, Any]]:
        checks: list[dict[str, Any]] = []
        root = self.database_root.parent.parent if self.database_root.name == "pro_database" else Path.cwd()
        checks.append(_check("Среда выполнения", "Корень приложения доступен", root.exists(), f"Root: {root}.", "Проверьте ORACLE_DOTA_ROOT и расположение файлов приложения."))
        checks.append(_check("Среда выполнения", "Можно записывать в data/pro_database", self.database_root.exists() or _can_create_directory(self.database_root), f"Папка базы: {self.database_root}.", "Проверьте права записи в папку data/pro_database."))
        checks.append(_check("Среда выполнения", "Пакет oracle_dota импортируется", _module_imports("oracle_dota"), "Python package oracle_dota доступен.", "Проверьте структуру файлов и PYTHONPATH внутри .app."))
        app_bundle = root / "Oracle Dota.app"
        checks.append(_check("macOS .app", "Бандл приложения найден", app_bundle.exists(), f"Путь: {app_bundle}.", "Пересоберите или обновите Oracle Dota.app."))
        app_web = app_bundle / "Contents" / "Resources" / "oracle_dota" / "web_app.py"
        checks.append(_check("macOS .app", "В .app есть web_app.py", app_web.exists(), f"Путь: {app_web}.", "Синхронизируйте исходники внутрь .app."))
        nested_apps = list((app_bundle / "Contents" / "Resources").glob("*.app")) if app_bundle.exists() else []
        checks.append({"area": "macOS .app", "name": "nested_app_detected", "status": "fail" if nested_apps else "ok", "details": f"nested_app_detected: {bool(nested_apps)}; active_app_root: {app_bundle}; active_code_path: {app_web}; nested: {[str(path) for path in nested_apps]}", "next_action": "Удалите вложенный .app из Contents/Resources и пересоберите приложение." if nested_apps else ""})
        return checks

    def _self_test_prediction_stack(self) -> list[dict[str, Any]]:
        checks: list[dict[str, Any]] = []
        try:
            from ..ai_analysis import AIConfig, check_ai_connection
            from ..data import demo_team_a, demo_team_b
            from ..draft import parse_draft
            from ..predictor import PredictionInput, predict_match
            from ..report_export import export_prediction_json, export_prediction_markdown

            prediction = predict_match(PredictionInput(team_a=demo_team_a(), team_b=demo_team_b(), draft_a=["Puck", "Crystal Maiden"], draft_b=["Axe", "Lina"]))
            payload = prediction.to_dict()
            checks.append(_check("Прогноз", "Демо-прогноз считается", 0 < prediction.team_a_probability < 1 and 0 < prediction.team_b_probability < 1, f"{prediction.team_a_name}: {prediction.team_a_probability:.3f}; {prediction.team_b_name}: {prediction.team_b_probability:.3f}.", "Проверьте predictor.py, модели и критерии."))
            checks.append(_check("Прогноз", "Вероятности суммируются в 100%", abs((prediction.team_a_probability + prediction.team_b_probability) - 1.0) < 0.000001, f"Сумма: {prediction.team_a_probability + prediction.team_b_probability:.6f}.", "Проверьте нормализацию вероятностей."))
            checks.append(_check("Драфт", "Парсер драфта работает", bool(parse_draft("Puck, Lina")), "Строка драфта разбирается.", "Проверьте draft.py и список героев."))
            exported_json = export_prediction_json({**payload, "api_key": "secret-value"})
            exported_md = export_prediction_markdown(payload)
            checks.append(_check("Экспорт", "JSON-экспорт работает и скрывает секреты", "secret-value" not in exported_json and "team_a_probability" in exported_json, "JSON report сформирован без секретов.", "Проверьте report_export.py."))
            checks.append(_check("Экспорт", "Markdown-экспорт работает", "Oracle Dota Report" in exported_md, "Markdown report сформирован.", "Проверьте report_export.py."))
            ai_status = check_ai_connection(AIConfig.from_sources({"enabled": False, "mock_mode": True}))
            checks.append({"area": "AI", "name": "AI-status не ломает программу", "status": "ok" if ai_status.get("status") in {"mock", "missing_key"} else "warning", "details": ai_status.get("message", ""), "next_action": "" if ai_status.get("status") in {"mock", "missing_key"} else "Проверьте AI-настройки."})
        except Exception as exc:
            checks.append({"area": "Прогноз", "name": "Стек прогнозирования", "status": "fail", "details": sanitize_text(str(exc)), "next_action": "Исправьте ошибку в predictor/draft/export/AI stack."})
        return checks

    def _database(self) -> ProMatchDatabase:
        return ProMatchDatabase(self.database_root, registry=DataSourceRegistry(self._configured_providers(100)))

    def _configured_providers(self, limit: int) -> list[DataProvider]:
        providers: list[DataProvider] = [OpenDotaProvider()]
        if limit != 100 and providers and isinstance(providers[0], OpenDotaProvider):
            providers[0].fetch_recent = lambda since_match_id=None: providers[0].fetch_matches_until_target_count(limit, before_match_id=since_match_id)["matches"]  # type: ignore[method-assign]
        return providers

    def _configured_health_snapshot(self) -> list[SourceHealthResult]:
        masks = self.credential_store.source_masks(self.catalog)
        results: list[SourceHealthResult] = []
        checked_at = int(time.time())
        for source in self.catalog.all():
            configured = bool(masks.get(source.source_id)) or not source.api_key_required
            if source.source_id == "opendota" and not masks.get(source.source_id):
                status = "no_key_required"
            elif configured:
                status = "partial"
            else:
                status = "not_configured"
            available = source.expected_capabilities if configured else []
            results.append(
                SourceHealthResult(
                    source_id=source.source_id,
                    status=status,
                    checked_at=checked_at,
                    latency_ms=0,
                    capabilities_available=available,
                    capabilities_missing=[] if configured else source.expected_capabilities,
                    error_message_ru=None if configured else "Ключ не сохранен.",
                    next_action_ru="Нажмите «Проверить подключение», чтобы выполнить сетевую проверку." if configured else "Получите ключ и вставьте его в карточку источника.",
                    key_mask=masks.get(source.source_id),
                )
            )
        return results

    def _all_key_masks(self) -> dict[str, str | None]:
        masks = self.credential_store.source_masks(self.catalog)
        for source_id, values in self.credential_store._load().items():
            if not isinstance(values, dict):
                continue
            masked = [mask_secret(value) for value in values.values() if value]
            if masked:
                masks.setdefault(source_id, masked[0])
        return masks

    def _probe_opendota_live(self) -> dict[str, Any]:
        def run() -> dict[str, Any]:
            key = self.credential_store.get_secret("opendota", "OPENDOTA_API_KEY")
            client = OpenDotaClient(cache_dir=self.database_root / "probe_cache", cache_ttl_seconds=30, use_cache=False, request_timeout_seconds=8, api_key=key, min_request_interval_seconds=0.0)
            rows = client.get_live_matches()
            usable = [row for row in rows if _live_row_usable(row)]
            with_current_map = [row for row in usable if int(row.get("game_time") or 0) >= 0 and row.get("match_id")]
            status = "ready" if usable else "limited" if rows else "broken"
            return _probe("opendota_live", "OpenDota live-матчи", status, f"Получено live: {len(rows)}; пригодно для выбора: {len(usable)}; с текущей картой: {len(with_current_map)}.", "Если live=0 во время матчей, подключайте PandaScore как fallback или проверяйте OpenDota /live.")

        return _safe_probe(run)

    def _probe_opendota_historical_details(self) -> dict[str, Any]:
        def run() -> dict[str, Any]:
            provider = OpenDotaProvider(api_key=self.credential_store.get_secret("opendota", "OPENDOTA_API_KEY"))
            rows = provider.fetch_recent_pro_matches(limit=3)
            if not rows:
                return _probe("opendota_details", "OpenDota proMatches/details", "broken", "proMatches вернул 0 матчей.", "Проверьте доступность OpenDota /proMatches.")
            first_id = rows[0].get("match_id")
            detail = provider.fetch_match_details(first_id)
            normalized = provider.fetch_matches_until_target_count(1)["matches"]
            match = normalized[0] if normalized else {}
            players = len(match.get("players") or [])
            draft = len((match.get("picks_bans") or []))
            status = "ready" if players >= 10 and draft > 0 else "limited"
            return _probe("opendota_details", "OpenDota proMatches/details", status, f"Recent: {len(rows)}; detail match_id={first_id}; players={players}; picks_bans={draft}.", "Если players/draft пустые, прогноз будет работать без полного live/draft контекста.")

        return _safe_probe(run)

    def _probe_pandascore_matches(self) -> dict[str, Any]:
        def run() -> dict[str, Any]:
            key = self.credential_store.get_secret("pandascore", "PANDASCORE_API_KEY")
            if not key:
                return _probe("pandascore_matches", "PandaScore running/upcoming", "not_configured", "Ключ PandaScore не сохранён.", "Сохраните PandaScore token, если нужен fallback для live/upcoming матчей.")
            client = PandaScoreClient(key)
            running = client.fetch_dota_matches("running", limit=10)
            upcoming = client.fetch_dota_matches("upcoming", limit=10)
            status = "ready" if running or upcoming else "limited"
            return _probe("pandascore_matches", "PandaScore running/upcoming", status, f"Running: {len(running)}; upcoming: {len(upcoming)}.", "Если 0/0 во время матчей, проверьте тариф PandaScore и Dota 2 coverage.")

        return _safe_probe(run)

    def _probe_the_odds_api_market(self) -> dict[str, Any]:
        def run() -> dict[str, Any]:
            key = self.credential_store.get_secret("the_odds_api", "THE_ODDS_API_KEY")
            if not key:
                return _probe("the_odds_api_market", "The Odds API Dota market", "not_configured", "Ключ The Odds API не сохранён.", "Сохраните ключ или используйте Oddin/ручные коэффициенты.")
            client = TheOddsApiClient(key)
            sport_key = client.dota_sport_key()
            if not sport_key:
                return _probe("the_odds_api_market", "The Odds API Dota market", "limited", "Sports list доступен, но Dota 2 market не найден.", "Этот provider нельзя считать рабочим для Dota 2, пока sport_key отсутствует.")
            events = client.fetch_dota_odds(sport_key)
            status = "ready" if events else "limited"
            return _probe("the_odds_api_market", "The Odds API Dota market", status, f"sport_key={sport_key}; events={len(events)}.", "Если events=0, рынок не будет учтён автоматически.")

        return _safe_probe(run)

    def _probe_oddin_market(self) -> dict[str, Any]:
        def run() -> dict[str, Any]:
            key = self.credential_store.get_secret("oddin_gg", "ODDIN_API_KEY")
            endpoint = self.credential_store.get_secret("oddin_gg", "ODDIN_API_URL")
            if not key or not endpoint:
                return _probe("oddin_market", "Oddin.gg odds feed", "not_configured", "Нет token или endpoint Oddin.gg.", "Для рабочего market baseline нужен B2B token + endpoint.")
            events = OddinOddsClient(key, endpoint).fetch_events()
            status = "ready" if events else "limited"
            return _probe("oddin_market", "Oddin.gg odds feed", status, f"Событий в feed: {len(events)}.", "Если feed пустой, проверьте endpoint, права доступа и Dota 2 coverage.")

        return _safe_probe(run)

    def _save_collection(self, result: TestDataCollectionResult) -> dict[str, Any]:
        payload = result.to_dict()
        self.last_collection_path.parent.mkdir(parents=True, exist_ok=True)
        self.last_collection_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload


def mask_secret(value: str | None) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    return "****" + text[-4:]


def normalize_credential_value(key_name: str, value: str | None) -> str:
    text = str(value or "").strip().strip('"').strip("'").strip()
    if key_name == "THE_ODDS_API_KEY":
        return normalize_query_key(text, "apiKey") or normalize_query_key(text, "key") or text
    if key_name == "PANDASCORE_API_KEY":
        return normalize_query_key(text, "token") or text.removeprefix("Bearer ").strip()
    if key_name == "ODDIN_API_KEY":
        parsed = parse_oddin_credential(text)
        return parsed.get("token") or normalize_query_key(text, "token") or text.removeprefix("Bearer ").strip()
    if key_name == "ODDIN_API_URL":
        parsed = parse_oddin_credential(text)
        return parsed.get("endpoint") or text
    return text


def normalize_query_key(value: str, query_name: str) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    if "=" in text and "://" not in text:
        query = parse_qs(text.lstrip("?"))
        found = query.get(query_name)
        return found[0].strip() if found and found[0].strip() else None
    if "://" in text:
        query = parse_qs(urlparse(text).query)
        found = query.get(query_name)
        return found[0].strip() if found and found[0].strip() else None
    return None


def sanitize_text(value: str) -> str:
    text = value
    for env_name in ("STRATZ_API_KEY", "PANDASCORE_API_KEY", "OPENDOTA_API_KEY", "THE_ODDS_API_KEY", "STEAM_API_KEY", "DATDOTA_API_KEY", "ODDIN_API_KEY"):
        secret = os.environ.get(env_name)
        if secret:
            text = text.replace(secret, mask_secret(secret) or "****")
    text = re.sub(r"(?i)(token|key|bearer)\s+([A-Za-z0-9_./+=-]{8,})", lambda match: f"{match.group(1)} {mask_secret(match.group(2))}", text)
    text = re.sub(r"(?i)(apiKey|key|token|access_token|api_key)=([^\s&]+)", lambda match: f"{match.group(1)}={mask_secret(match.group(2))}", text)
    return text


def sanitize_payload(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {key: sanitize_payload(value) for key, value in payload.items() if "secret" not in str(key).lower()}
    if isinstance(payload, list):
        return [sanitize_payload(item) for item in payload]
    if isinstance(payload, str):
        return sanitize_text(payload)
    return payload


def _build_catalog() -> dict[str, SourceDescriptor]:
    rows = [
        SourceDescriptor("opendota", "OpenDota", "Поиск pro-матчей, детали матчей, драфты и базовая статистика.", "Базовый сбор матчей и первичная аналитика.", False, "optional_api_key", "OPENDOTA_API_KEY", "Открыть OpenDota API Keys", "https://www.opendota.com/api-keys", "Документация OpenDota", "https://docs.opendota.com/", "Можно работать бесплатно без ключа, но ключ полезен для лимитов.", ["pro_match_discovery", "match_details", "picks_bans", "players", "basic_match_stats", "replay_parsed_data_if_available"], "Получить recent pro match и details по match_id.", ["Не всегда есть подтвержденные роли/линии и replay-parsed поля."], 10),
        SourceDescriptor("pandascore", "PandaScore", "Live/upcoming матчи, команды, турниры и сверка названий.", "Стабильное расписание и идентификация матчей для live-прогноза.", True, "bearer", "PANDASCORE_API_KEY", "Открыть PandaScore", "https://pandascore.co/", "Документация PandaScore", "https://developers.pandascore.co/docs/introduction", "Нужен Access Token; публичный API покрывает матчи, но не является основным odds feed.", ["live_match_discovery", "upcoming_match_discovery", "team_matching"], "Получить running/upcoming Dota 2 match.", ["Коэффициенты букмекеров могут отсутствовать в публичном API и зависеть от тарифа/контракта."], 35),
        SourceDescriptor("valve_steam", "Valve / Steam", "Официальная сверка доступных Steam Web API методов.", "Официальные данные, если доступен нужный Dota endpoint.", True, "query_key", "STEAM_API_KEY", "Открыть Steam Web API Key", "https://steamcommunity.com/dev/apikey", "Документация Steam Web API", "https://developer.valvesoftware.com/wiki/Steam_Web_API", "Нужен Steam аккаунт; не все Dota match details доступны публично.", ["official_match_details"], "Минимальный GetSupportedAPIList.", ["Официальные Dota endpoints могут быть ограничены."], 50),
        SourceDescriptor("oddin_gg", "Oddin.gg", "B2B odds feed для esports: коэффициенты, рыночная вероятность и live-линия.", "Основной market baseline для Dota 2, если выдан контрактный доступ.", True, "bearer_plus_endpoint", "ODDIN_API_KEY", "Запросить Oddin.gg demo", "https://oddin.gg/", "Oddin.gg betting solutions", "https://oddin.gg/", "Нужен B2B доступ: token + endpoint odds feed.", ["odds_feed_contract", "dota2_market_coverage", "odds", "bookmaker_count", "market_probability", "timestamped_market_snapshot"], "Проверить endpoint odds feed и наличие событий Dota 2.", ["Без выданного endpoint приложение не может получить рынок, даже если token сохранен."], 55),
        SourceDescriptor("the_odds_api", "The Odds API", "Коэффициенты букмекеров и рыночная вероятность.", "Market baseline, no-vig probability и движение линии.", True, "query_key", "THE_ODDS_API_KEY", "Открыть The Odds API", "https://the-odds-api.com/", "Документация The Odds API", "https://the-odds-api.com/liveapi/guides/v4/", "Нужен ключ; Dota 2 markets зависят от покрытия и тарифа.", ["odds", "bookmaker_count", "market_probability", "market_movement", "timestamped_market_snapshot"], "Проверить sports list и наличие Dota 2 markets.", ["Dota 2 odds могут отсутствовать в регионе или тарифе."], 60),
    ]
    return {row.source_id: row for row in rows}


def parse_oddin_credential(value: str | None) -> dict[str, str]:
    text = str(value or "").strip().strip('"').strip("'").strip()
    result: dict[str, str] = {}
    if not text:
        return result
    endpoint_match = re.search(r"(?i)(?:endpoint|url|feed_url)\s*=\s*([^\s]+)", text)
    token_match = re.search(r"(?i)(?:token|key|bearer)\s*[=: ]\s*([A-Za-z0-9_./+=-]{8,})", text)
    if endpoint_match:
        result["endpoint"] = endpoint_match.group(1).strip()
    elif text.startswith("http"):
        result["endpoint"] = text
    if token_match:
        result["token"] = token_match.group(1).strip()
    elif not text.startswith("http") and "=" not in text:
        result["token"] = text.removeprefix("Bearer ").strip()
    return result


def _latency_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _http_error_message(status: str, source_name: str, exc: ProviderHttpError | None = None) -> str:
    if status == "rate_limited":
        return f"{source_name}: превышен лимит запросов."
    if exc and exc.status_code in {401, 403}:
        return f"{source_name}: ключ отклонен API. Проверьте, что вставлен сам token без лишнего текста."
    if exc and exc.status_code == 422:
        return f"{source_name}: API принял запрос, но не смог обработать параметры. Проверьте формат ключа."
    return f"{source_name}: источник вернул ошибку HTTP."


def _next_action_for_http(status: str, source_id: str | None = None) -> str:
    if status == "rate_limited":
        return "Подождите, уменьшите частоту запросов или проверьте тариф."
    if source_id == "stratz":
        return "Вставьте token из STRATZ My Tokens. Можно вставлять с Bearer или без него, приложение очистит лишний префикс."
    if source_id == "pandascore":
        return "Вставьте Access Token из PandaScore Dashboard. Этот источник нужен для матчей/live, а не как основной betting odds feed."
    if source_id == "oddin_gg":
        return "Вставьте token и endpoint Oddin odds feed в формате endpoint=https://... token=... . Без endpoint проверка будет частичной."
    if source_id == "the_odds_api":
        return "Вставьте только API key из The Odds API Dashboard. Если вставите ссылку с apiKey=..., приложение извлечет ключ автоматически."
    return "Проверьте ключ, endpoint и доступность источника."


def _next_actions_for_audit(total: int, missing_sources: list[str], blockers: list[str], enrichment_ready: bool | None = None) -> list[str]:
    actions: list[str] = []
    if total < TARGET_MIN_PRO_MATCHES:
        actions.append("Доберите базу минимум до 10 000 pro-матчей, лучше до 25 000+.")
    if enrichment_ready is False:
        actions.append("Запустите обогащение базы ролями/линиями игроков и коэффициентами, затем повторите аудит.")
    if missing_sources:
        actions.append("Подключите источники: " + ", ".join(missing_sources) + ".")
    if blockers:
        actions.append("Запустите «Проверить сбор данных» и посмотрите причину остановки.")
    return actions or ["База выглядит готовой к обучению и backtest."]


def _collection_next_actions(status: dict[str, Any], source_errors: dict[str, str]) -> list[str]:
    actions = list(status.get("warnings") or [])
    if source_errors:
        actions.append("Разберите ошибки источников: " + ", ".join(source_errors.keys()))
    return actions or ["Тестовый сбор прошел без критических предупреждений."]


def _stopped_reason(limit: int, progress: dict[str, Any], source_errors: dict[str, str]) -> str:
    if source_errors:
        return "error"
    if int(progress.get("added_or_updated", 0) or 0) >= limit:
        return "target_reached"
    return "source_returned_no_more_matches"


def _read_json_file(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _diagnostic_markdown(payload: dict[str, Any]) -> str:
    status = payload.get("database_status", {})
    integrity = payload.get("integrity_audit", {})
    actions = payload.get("next_actions", [])
    lines = [
        "# Oracle Dota: диагностический отчет",
        "",
        f"- Версия: {payload.get('app_version')}",
        f"- Матчей в базе: {status.get('total_matches', 0)}",
        f"- Пригодно для обучения: {status.get('eligible_for_training', 0)}",
        f"- Статус аудита: {integrity.get('status', 'нет аудита')}",
        f"- Общий балл: {integrity.get('total_score', 0)}",
        "",
        "## Следующие действия",
    ]
    lines.extend(f"- {item}" for item in actions)
    lines.extend(["", f"Audit ID: {integrity.get('audit_id', uuid.uuid4())}"])
    return "\n".join(lines)


def _safe_call(fn: Any, fallback: Any) -> Any:
    try:
        return fn()
    except Exception:
        return fallback


def _can_create_directory(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    return True


def _module_imports(module_name: str) -> bool:
    try:
        importlib.import_module(module_name)
    except Exception:
        return False
    return True


def _check(area: str, name: str, condition: bool, details: str, next_action: str) -> dict[str, Any]:
    return {
        "area": area,
        "name": name,
        "status": "ok" if condition else "warning",
        "details": details,
        "next_action": "" if condition else next_action,
    }


def _ratio_check(area: str, name: str, value: int, total: int, threshold: float, next_action: str) -> dict[str, Any]:
    ratio = value / max(1, total)
    status = "ok" if total and ratio >= threshold else "warning"
    return {
        "area": area,
        "name": name,
        "status": status,
        "details": f"{value}/{total} ({ratio:.1%}).",
        "next_action": "" if status == "ok" else next_action,
    }


def _self_test_summary(checks: list[dict[str, Any]]) -> dict[str, Any]:
    ok = sum(item.get("status") == "ok" for item in checks)
    warnings = sum(item.get("status") == "warning" for item in checks)
    fails = sum(item.get("status") == "fail" for item in checks)
    overall = "broken" if fails else "partial" if warnings else "ready"
    return {
        "overall_status": overall,
        "ok": ok,
        "warnings": warnings,
        "failures": fails,
        "total_checks": len(checks),
    }


def _self_test_next_actions(checks: list[dict[str, Any]], total: int, eligible: int, excluded: int) -> list[str]:
    actions: list[str] = []
    for check in checks:
        if check.get("status") in {"warning", "fail"} and check.get("next_action"):
            action = str(check["next_action"])
            if action not in actions:
                actions.append(action)
    if excluded > eligible:
        actions.insert(0, "Сначала разберите причины исключения матчей: сейчас исключенных больше или почти столько же, сколько пригодных.")
    if total < TARGET_MIN_PRO_MATCHES:
        actions.insert(0, "Главный лимит production-прогноза: база меньше 10 000 матчей.")
    return actions[:12] or ["Критических действий нет: можно запускать обучение/backtest."]


def _collection_pipeline_stages(
    status: dict[str, Any],
    health: list[SourceHealthResult],
    integrity: dict[str, Any] | None,
    latest_collection: dict[str, Any] | None,
    sample: list[Any],
    database_root: Path,
) -> list[dict[str, Any]]:
    total = int(status.get("total_matches") or 0)
    raw = int(status.get("raw_matches") or 0)
    processed = int(status.get("processed_matches") or 0)
    eligible = int(status.get("eligible_for_training") or 0)
    excluded = int(status.get("excluded_from_training") or 0)
    enrichment = status.get("enrichment_coverage") or {}
    roles_ratio = float(enrichment.get("roles_ratio") or 0)
    lanes_ratio = float(enrichment.get("lanes_ratio") or 0)
    market_ratio = float(enrichment.get("market_ratio") or 0)
    source_ids = {item.source_id: item for item in health}
    integrity_status = (integrity or {}).get("status")
    integrity_score = int((integrity or {}).get("total_score") or 0)
    sample_total = len(sample)
    sample_full_draft = sum(_match_has_full_draft(match) for match in sample)
    sample_players = sum(len(getattr(match, "players", []) or []) >= 10 for match in sample)
    sample_roles = sum(_match_confirmed_roles(match) >= 10 for match in sample)
    sample_lanes = sum(_match_confirmed_lanes(match) >= 10 for match in sample)
    raw_root = database_root / "raw"
    training_root = database_root / "training"
    stages = [
        _stage("catalog", "Каталог источников", "ready" if health else "broken", f"Источников описано: {len(health)}.", "Каталог должен грузиться до любых сетевых проверок."),
        _stage("historical_discovery", "Поиск исторических pro-матчей", "ready" if raw > 0 else "broken", f"Raw матчей: {raw}; папка: {raw_root}.", "Если raw=0, не работает discovery/download historical данных."),
        _stage("normalization", "Нормализация матчей", "ready" if processed >= max(1, raw * 0.9) else "limited" if processed else "broken", f"Processed: {processed}; raw: {raw}.", "Проверьте normalizer/provider errors, если processed сильно меньше raw."),
        _stage("training_dataset", "Обучающий датасет", "ready" if eligible >= TARGET_MIN_PRO_MATCHES else "limited" if eligible else "broken", f"Training: {eligible}; excluded: {excluded}; папка: {training_root}.", "Минимум для рабочего режима: 10 000 пригодных матчей."),
        _stage("draft_players", "Драфты и игроки", "ready" if sample_total and sample_full_draft / sample_total >= 0.95 and sample_players / sample_total >= 0.95 else "limited", f"Sample {sample_total}: полный драфт {sample_full_draft}, 10 игроков {sample_players}.", "Если неполно, чинить match details и picks/bans."),
        _stage("roles_lanes", "Роли и линии", "ready" if roles_ratio >= 0.95 and lanes_ratio >= 0.95 else "limited", f"Coverage: роли {roles_ratio:.1%}, линии {lanes_ratio:.1%}; sample роли {sample_roles}, линии {sample_lanes}.", "Если просело, запускать enrichment и/или подключать источник ролей."),
        _stage("live_matches", "Live-матчи и текущая карта", "ready" if source_ids.get("opendota") and source_ids["opendota"].status in {"partial", "connected", "no_key_required"} else "limited", f"OpenDota status: {source_ids.get('opendota').status if source_ids.get('opendota') else 'нет'}.", "Нужна отдельная live-проверка с сетью, если список матчей пустой."),
        _stage("market", "Рынок коэффициентов", "ready" if market_ratio > 0 else "limited", f"Исторический market coverage: {market_ratio:.1%}; Oddin: {source_ids.get('oddin_gg').status if source_ids.get('oddin_gg') else 'нет'}.", "Без Oddin/API рынок должен быть явно отключен или введен вручную."),
        _stage("integrity", "Глубокий аудит базы", "ready" if integrity_status in {"ready", "partial"} and integrity_score >= 80 else "limited", f"Последний audit: {integrity_status or 'нет'}, score {integrity_score}.", "Запускайте глубокий аудит после крупных сборов, но не внутри быстрого self-test."),
        _stage("controlled_collection", "Контрольный тест сбора", "ready" if latest_collection and latest_collection.get("stopped_reason") == "target_reached" else "limited", _test_collection_summary(latest_collection), "Нажмите «Проверить сбор данных» после правок источников."),
    ]
    return stages


def _stage(key: str, name: str, status: str, details: str, next_action: str) -> dict[str, Any]:
    return {
        "key": key,
        "name": name,
        "status": status,
        "details": details,
        "next_action": "" if status == "ready" else next_action,
    }


def _collection_audit_summary(stages: list[dict[str, Any]]) -> dict[str, Any]:
    ready = sum(item.get("status") == "ready" for item in stages)
    limited = sum(item.get("status") == "limited" for item in stages)
    broken = sum(item.get("status") == "broken" for item in stages)
    overall = "broken" if broken else "partial" if limited else "ready"
    return {"overall_status": overall, "ready": ready, "limited": limited, "broken": broken, "total_stages": len(stages)}


def _collection_audit_next_actions(stages: list[dict[str, Any]]) -> list[str]:
    actions: list[str] = []
    for stage in stages:
        if stage.get("status") != "ready" and stage.get("next_action"):
            action = str(stage["next_action"])
            if action not in actions:
                actions.append(action)
    return actions or ["Конвейер сбора данных выглядит готовым."]


def _probe(key: str, name: str, status: str, details: str, next_action: str) -> dict[str, Any]:
    return {
        "key": key,
        "name": name,
        "status": status,
        "details": details,
        "next_action": "" if status == "ready" else next_action,
    }


def _safe_probe(fn: Any) -> dict[str, Any]:
    try:
        return fn()
    except Exception as exc:
        return {
            "key": "unknown",
            "name": "Проверка источника",
            "status": "broken",
            "details": sanitize_text(str(exc)),
            "next_action": "Проверьте сеть, ключи, лимиты и формат ответа API.",
        }


def _live_row_usable(row: Any) -> bool:
    if not isinstance(row, dict):
        return False
    if int(row.get("match_id") or 0) <= 0:
        return False
    radiant = int(row.get("team_id_radiant") or 0)
    dire = int(row.get("team_id_dire") or 0)
    if radiant > 0 and dire > 0:
        return True
    players = row.get("players")
    if not isinstance(players, list):
        return False
    teams = {int(player.get("team") or -1) for player in players if isinstance(player, dict)}
    return 0 in teams and 1 in teams


def _probe_summary(probes: list[dict[str, Any]]) -> dict[str, Any]:
    ready = sum(item.get("status") == "ready" for item in probes)
    limited = sum(item.get("status") in {"limited", "not_configured"} for item in probes)
    broken = sum(item.get("status") == "broken" for item in probes)
    overall = "broken" if broken else "partial" if limited else "ready"
    return {"overall_status": overall, "ready": ready, "limited": limited, "broken": broken, "total_probes": len(probes)}


def _probe_next_actions(probes: list[dict[str, Any]]) -> list[str]:
    actions: list[str] = []
    for probe in probes:
        if probe.get("status") != "ready" and probe.get("next_action"):
            action = str(probe["next_action"])
            if action not in actions:
                actions.append(action)
    return actions or ["Все live/API проверки прошли."]


def _source_health_summary(result: SourceHealthResult) -> str:
    parts = [
        f"Статус: {result.status}.",
        f"Дает: {', '.join(result.capabilities_available) or 'нет подтвержденных возможностей'}.",
        f"Не хватает: {', '.join(result.capabilities_missing) or 'нет'}.",
    ]
    if result.error_message_ru:
        parts.append(result.error_message_ru)
    if result.key_mask:
        parts.append(f"Ключ: {result.key_mask}.")
    return " ".join(parts)


def _test_collection_summary(payload: dict[str, Any] | None) -> str:
    if not payload:
        return "Тестовый сбор еще не запускался."
    return f"Причина остановки: {payload.get('stopped_reason')}; сохранено: {payload.get('matches_saved')}; дубли: {payload.get('duplicates')}; ошибки: {payload.get('failed_matches')}."


def _top_exclusion_reasons(matches: list[Any]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for match in matches:
        for reason in getattr(match, "training_exclusion_reasons", []) or []:
            counts[str(reason)] = counts.get(str(reason), 0) + 1
    return [{"reason": reason, "count": count} for reason, count in sorted(counts.items(), key=lambda item: item[1], reverse=True)[:10]]


def _top_missing_fields(matches: list[Any]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for match in matches:
        for field_name in getattr(match, "missing_fields", []) or []:
            counts[str(field_name)] = counts.get(str(field_name), 0) + 1
    return [{"field": field_name, "count": count} for field_name, count in sorted(counts.items(), key=lambda item: item[1], reverse=True)[:10]]


def _match_has_full_draft(match: Any) -> bool:
    final_draft = getattr(match, "final_draft", {}) or {}
    return len([hero for heroes in final_draft.values() for hero in heroes if hero]) == 10


def _match_confirmed_roles(match: Any) -> int:
    return sum(1 for player in getattr(match, "players", []) or [] if getattr(player, "role", None) and getattr(player, "role_confidence", 0) >= 0.6)


def _match_confirmed_lanes(match: Any) -> int:
    return sum(1 for player in getattr(match, "players", []) or [] if getattr(player, "lane", None) and getattr(player, "lane_confidence", 0) >= 0.6)
