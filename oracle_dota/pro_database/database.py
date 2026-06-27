from __future__ import annotations

import gzip
import json
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Protocol


TARGET_MIN_PRO_MATCHES = 10_000
TARGET_IDEAL_PRO_MATCHES = 25_000
TARGET_MAX_PRO_MATCHES = 50_000


@dataclass(frozen=True)
class NormalizedPlayerInMatch:
    account_id: int | None
    player_name: str
    team_id: int | None
    team_name: str
    hero_id: int | None
    hero_name: str
    role: str | None = None
    role_source: str | None = None
    role_confidence: float = 0.0
    lane: str | None = None
    lane_source: str | None = None
    lane_confidence: float = 0.0
    kills: int | None = None
    deaths: int | None = None
    assists: int | None = None
    gpm: int | None = None
    xpm: int | None = None
    net_worth: int | None = None
    hero_damage: int | None = None
    tower_damage: int | None = None
    healing: int | None = None
    items: list[int] = field(default_factory=list)
    item_timings: dict[str, int] = field(default_factory=dict)
    level_timings: dict[str, int] = field(default_factory=dict)
    available_fields: list[str] = field(default_factory=list)
    missing_fields: list[str] = field(default_factory=list)
    source_confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


@dataclass(frozen=True)
class NormalizedProMatch:
    match_id: int
    source_ids: dict[str, str]
    start_time: int | None
    end_time: int | None = None
    patch: str | None = None
    tournament_name: str | None = None
    league_id: int | None = None
    tournament_tier: str | None = None
    stage: str | None = None
    best_of: int | None = None
    team_a_id: int | None = None
    team_a_name: str = ""
    team_b_id: int | None = None
    team_b_name: str = ""
    radiant_team_id: int | None = None
    radiant_team_name: str = ""
    dire_team_id: int | None = None
    dire_team_name: str = ""
    winner_team_id: int | None = None
    winner_side: str | None = None
    radiant_win: bool | None = None
    duration: int | None = None
    tournament_id: int | None = None
    radiant_score: int | None = None
    dire_score: int | None = None
    picks: list[dict[str, Any]] = field(default_factory=list)
    bans: list[dict[str, Any]] = field(default_factory=list)
    final_draft: dict[str, list[int]] = field(default_factory=dict)
    pick_order: list[int] = field(default_factory=list)
    ban_order: list[int] = field(default_factory=list)
    radiant_players: list[dict[str, Any]] = field(default_factory=list)
    dire_players: list[dict[str, Any]] = field(default_factory=list)
    players: list[NormalizedPlayerInMatch] = field(default_factory=list)
    roles: dict[int, str] = field(default_factory=dict)
    lanes: dict[int, str] = field(default_factory=dict)
    player_heroes: dict[int, int] = field(default_factory=dict)
    player_roles: dict[int, str] = field(default_factory=dict)
    role_confirmation_status: str = "unconfirmed"
    lane_assignments: dict[int, str] = field(default_factory=dict)
    lane_confirmation_status: str = "unconfirmed"
    first_pick_team: int | None = None
    data_sources: list[str] = field(default_factory=list)
    source_conflicts: list[str] = field(default_factory=list)
    missing_fields: list[str] = field(default_factory=list)
    quality_score: int = 0
    is_valid_for_training: bool = False
    validation_errors: list[str] = field(default_factory=list)
    validation_warnings: list[str] = field(default_factory=list)
    data_quality_score: int = 0
    data_quality_report: dict[str, Any] = field(default_factory=dict)
    raw_source_paths: dict[str, str] = field(default_factory=dict)
    eligible_for_training: bool = False
    training_exclusion_reasons: list[str] = field(default_factory=list)
    created_at: int = field(default_factory=lambda: int(time.time()))
    updated_at: int = field(default_factory=lambda: int(time.time()))

    def to_dict(self) -> dict[str, Any]:
        payload = dict(self.__dict__)
        payload["players"] = [player.to_dict() for player in self.players]
        payload["eligible_for_training"] = self.is_valid_for_training or self.eligible_for_training
        payload["data_quality_score"] = self.quality_score or self.data_quality_score
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "NormalizedProMatch":
        players = [
            NormalizedPlayerInMatch(**player)
            for player in payload.get("players", [])
            if isinstance(player, dict)
        ]
        data = dict(payload)
        data["players"] = players
        data.setdefault("radiant_team_name", data.get("team_a_name", ""))
        data.setdefault("dire_team_name", data.get("team_b_name", ""))
        data.setdefault("radiant_win", None)
        data.setdefault("winner_side", None)
        data.setdefault("tournament_id", data.get("league_id"))
        data.setdefault("radiant_players", [])
        data.setdefault("dire_players", [])
        data.setdefault("roles", {})
        data.setdefault("lanes", {})
        data.setdefault("quality_score", data.get("data_quality_score", 0))
        data.setdefault("is_valid_for_training", data.get("eligible_for_training", False))
        data.setdefault("validation_errors", data.get("training_exclusion_reasons", []))
        data.setdefault("validation_warnings", [])
        allowed = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in allowed})


@dataclass(frozen=True)
class ValidationResult:
    is_valid_for_training: bool
    quality_score: int
    critical_errors: list[str]
    warnings: list[str]
    missing_fields: list[str]
    source_conflicts: list[str]
    normalized_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


@dataclass(frozen=True)
class SourceStatus:
    name: str
    configured: bool
    available: bool
    missing_capabilities: list[str]
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class DataProvider(Protocol):
    name: str

    def status(self) -> SourceStatus:
        ...

    def fetch_recent(self, since_match_id: int | None = None) -> list[dict[str, Any]]:
        ...


class NotConfiguredProvider:
    def __init__(self, name: str, missing_capabilities: list[str]) -> None:
        self.name = name
        self.missing_capabilities = missing_capabilities

    def status(self) -> SourceStatus:
        return SourceStatus(self.name, configured=False, available=False, missing_capabilities=self.missing_capabilities)

    def fetch_recent(self, since_match_id: int | None = None) -> list[dict[str, Any]]:
        return []


class DataSourceRegistry:
    def __init__(self, providers: list[DataProvider] | None = None) -> None:
        self.providers: dict[str, DataProvider] = {provider.name: provider for provider in (providers or default_providers())}

    def statuses(self) -> list[SourceStatus]:
        return [provider.status() for provider in self.providers.values()]

    def configured(self) -> list[DataProvider]:
        return [provider for provider in self.providers.values() if provider.status().configured]

    def to_dict(self) -> dict[str, Any]:
        statuses = self.statuses()
        return {
            "connected_sources": [status.name for status in statuses if status.configured],
            "not_configured_sources": [status.name for status in statuses if not status.configured],
            "source_statuses": [status.to_dict() for status in statuses],
        }


class RawDataStorage:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, source: str, source_id: str, payload: dict[str, Any]) -> str:
        # Сырой ответ — это архив (нигде не читается при работе), поэтому пишем
        # gzip без отступов: на порядок меньше места, чем .json с indent=2.
        directory = self.root / source
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{source_id}.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
        legacy = directory / f"{source_id}.json"
        if legacy.exists():
            try:
                legacy.unlink()
            except OSError:
                pass
        return str(path)


class ProcessedFeatureStorage:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save_match(self, match: NormalizedProMatch) -> None:
        path = self.root / f"{match.match_id}.json"
        path.write_text(json.dumps(match.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    def save_rejected(self, match: NormalizedProMatch) -> None:
        path = self.root / f"{match.match_id}.json"
        payload = match.to_dict()
        payload["rejected_at"] = int(time.time())
        payload["rejection_reasons"] = match.validation_errors or match.training_exclusion_reasons
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_all(self) -> list[NormalizedProMatch]:
        matches: list[NormalizedProMatch] = []
        for path in sorted(self.root.glob("*.json")):
            matches.append(NormalizedProMatch.from_dict(json.loads(path.read_text(encoding="utf-8"))))
        return matches

    def load_sample(self, limit: int = 500) -> list[NormalizedProMatch]:
        matches: list[NormalizedProMatch] = []
        for path in sorted(self.root.glob("*.json"))[: max(0, limit)]:
            matches.append(NormalizedProMatch.from_dict(json.loads(path.read_text(encoding="utf-8"))))
        return matches


class MatchDeduplicator:
    def deduplicate(self, matches: list[NormalizedProMatch]) -> list[NormalizedProMatch]:
        seen: set[tuple[int | None, int | None, int | None, int | None]] = set()
        result: list[NormalizedProMatch] = []
        for match in matches:
            key = (match.match_id, match.start_time, match.radiant_team_id, match.dire_team_id)
            if key in seen:
                continue
            seen.add(key)
            result.append(match)
        return result


class TrainingDatasetEligibilityChecker:
    REQUIRED_FIELDS = ("match_id", "start_time", "winner_team_id", "radiant_team_id", "dire_team_id")

    def check(self, match: NormalizedProMatch) -> tuple[bool, list[str]]:
        validation = validate_normalized_match(match)
        return validation.is_valid_for_training, validation.critical_errors


def validate_normalized_match(match: NormalizedProMatch) -> ValidationResult:
    critical: list[str] = []
    warnings: list[str] = []
    missing: list[str] = []

    def require(field_name: str, label: str | None = None) -> Any:
        value = getattr(match, field_name)
        if value in (None, "", 0, [], {}):
            missing.append(field_name)
            critical.append(label or f"missing {field_name}")
        return value

    match_id = require("match_id", "missing match_id")
    radiant_team_id = require("radiant_team_id", "missing radiant_team_id")
    dire_team_id = require("dire_team_id", "missing dire_team_id")
    winner_team_id = require("winner_team_id", "missing winner_team_id")
    start_time = require("start_time", "missing start_time")

    if radiant_team_id and dire_team_id and radiant_team_id == dire_team_id:
        critical.append("radiant_team_id == dire_team_id")
    if winner_team_id and radiant_team_id and dire_team_id and winner_team_id not in {radiant_team_id, dire_team_id}:
        critical.append("winner_team_id не равен radiant_team_id или dire_team_id")
    if start_time is not None and (not isinstance(start_time, int) or start_time <= 0):
        critical.append("invalid start_time")
    if not match.players:
        missing.append("players")
        critical.append("missing players")
    elif len(match.players) != 10:
        critical.append("players count != 10")
    if not match.final_draft:
        missing.append("final_draft")
        critical.append("missing final_draft")
    else:
        radiant_heroes = _draft_side(match.final_draft, "radiant")
        dire_heroes = _draft_side(match.final_draft, "dire")
        if len(radiant_heroes) != 5 or len(dire_heroes) != 5:
            critical.append("final_draft не содержит 5 героев Radiant и 5 героев Dire")
        heroes = [*radiant_heroes, *dire_heroes]
        if len(heroes) != len(set(heroes)):
            critical.append("duplicate heroes in final_draft")
    if not _winner_side(match):
        critical.append("невозможно определить сторону победителя")
    if match.source_conflicts:
        critical.extend([conflict for conflict in match.source_conflicts if "winner" in conflict or "team" in conflict])

    if not match.patch:
        missing.append("patch")
        warnings.append("missing patch")
    if not (match.tournament_name or match.tournament_id or match.league_id):
        warnings.append("missing tournament")
    if _confirmed_player_roles(match) < 10:
        warnings.append("missing roles")
    if _confirmed_player_lanes(match) < 10:
        warnings.append("missing lanes")
    if not (match.data_quality_report.get("market") if isinstance(match.data_quality_report, dict) else False):
        warnings.append("missing market odds")
    if any(player.kills is None or player.gpm is None for player in match.players):
        warnings.append("missing player statistics")
    if not match.data_quality_report.get("hero_stats") if isinstance(match.data_quality_report, dict) else True:
        warnings.append("missing hero statistics")
    if any(player.source_confidence and player.source_confidence < 0.5 for player in match.players):
        warnings.append("low source confidence")

    quality = 100 - len(set(critical)) * 14 - len(set(warnings)) * 4
    quality = max(0, min(100, quality))
    return ValidationResult(
        is_valid_for_training=not critical,
        quality_score=quality,
        critical_errors=sorted(set(critical)),
        warnings=sorted(set(warnings)),
        missing_fields=sorted(set(missing)),
        source_conflicts=list(match.source_conflicts),
        normalized_summary={
            "match_id": match_id,
            "radiant_team_id": radiant_team_id,
            "dire_team_id": dire_team_id,
            "winner_team_id": winner_team_id,
            "winner_side": _winner_side(match),
            "start_time": start_time,
            "players_count": len(match.players),
            "radiant_draft_count": len(_draft_side(match.final_draft, "radiant")),
            "dire_draft_count": len(_draft_side(match.final_draft, "dire")),
        },
    )


class MissingDataReporter:
    def report_match(self, match: NormalizedProMatch) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for field_name in match.missing_fields:
            rows.append(missing_item(field_name, "pro_database", "high", "Поле нужно для обучения или проверки прогноза.", "подключить источник с этим полем"))
        for reason in match.training_exclusion_reasons:
            rows.append(missing_item(reason, "training_dataset", "critical", "Матч нельзя включить в обучение без этого поля.", "добрать raw data или исключить матч"))
        return rows


class DataQualityReporter:
    def report_database(self, matches: list[NormalizedProMatch], registry: DataSourceRegistry | None = None) -> dict[str, Any]:
        total = len(matches)
        validations = [validate_normalized_match(match) for match in matches]
        eligible = sum(result.is_valid_for_training for result in validations)
        excluded = total - eligible
        score = 100
        warnings: list[str] = []
        if total < TARGET_MIN_PRO_MATCHES:
            score -= 35
            warnings.append("База не достигла минимального целевого размера 10 000 матчей. Результаты предварительные.")
        if eligible and total and eligible / total < 0.75:
            score -= 15
            warnings.append("Много матчей исключено из обучающего датасета.")
        source_payload = registry.to_dict() if registry else {}
        if source_payload.get("not_configured_sources"):
            score -= 10
            warnings.append("Часть источников не настроена; недоступны роли, линии, рынок или составы.")
        return {
            "total_matches": total,
            "target_min_matches": TARGET_MIN_PRO_MATCHES,
            "target_ideal_matches": TARGET_IDEAL_PRO_MATCHES,
            "eligible_for_training": eligible,
            "excluded_from_training": excluded,
            "data_version": "pro-db-v1",
            "last_updated": max((match.updated_at for match in matches), default=None),
            "score": max(0, score),
            "warnings": warnings,
            "top_validation_errors": _top_items([item for result in validations for item in result.critical_errors]),
            "top_validation_warnings": _top_items([item for result in validations for item in result.warnings]),
            **source_payload,
        }


class MatchNormalizer:
    def __init__(self, eligibility: TrainingDatasetEligibilityChecker | None = None) -> None:
        self.eligibility = eligibility or TrainingDatasetEligibilityChecker()

    def normalize(self, raw: dict[str, Any], source: str, raw_path: str = "") -> NormalizedProMatch:
        match_id = _int(raw.get("match_id")) or _int(raw.get("id")) or 0
        radiant_team_id = _int(raw.get("radiant_team_id") or raw.get("team_id_radiant"))
        dire_team_id = _int(raw.get("dire_team_id") or raw.get("team_id_dire"))
        radiant_win = _bool_or_none(raw.get("radiant_win"))
        winner = _winner_from_fields(radiant_win, radiant_team_id, dire_team_id, _int(raw.get("winner_team_id")))
        players = _players(raw)
        final_draft = _final_draft(players, radiant_team_id, dire_team_id, raw)
        missing = _missing_fields(
            {
                "start_time": raw.get("start_time") or raw.get("begin_at"),
                "winner_team_id": winner,
                "radiant_team_id": radiant_team_id,
                "dire_team_id": dire_team_id,
                "players": players,
                "final_draft": final_draft,
            }
        )
        base = NormalizedProMatch(
            match_id=match_id,
            source_ids={source: str(match_id)},
            start_time=_int(raw.get("start_time") or raw.get("begin_at")),
            patch=_text(raw.get("patch")),
            tournament_name=_text(raw.get("tournament_name") or raw.get("league_name")),
            league_id=_int(raw.get("league_id")),
            tournament_id=_int(raw.get("tournament_id") or raw.get("league_id")),
            tournament_tier=_text(raw.get("tournament_tier") or raw.get("league_tier")),
            best_of=_int(raw.get("best_of")),
            team_a_id=radiant_team_id,
            team_a_name=_text(raw.get("radiant_name") or raw.get("team_name_radiant")),
            team_b_id=dire_team_id,
            team_b_name=_text(raw.get("dire_name") or raw.get("team_name_dire")),
            radiant_team_id=radiant_team_id,
            radiant_team_name=_text(raw.get("radiant_name") or raw.get("team_name_radiant")),
            dire_team_id=dire_team_id,
            dire_team_name=_text(raw.get("dire_name") or raw.get("team_name_dire")),
            winner_team_id=winner,
            winner_side="radiant" if winner and winner == radiant_team_id else "dire" if winner and winner == dire_team_id else None,
            radiant_win=radiant_win,
            duration=_int(raw.get("duration") or raw.get("duration_seconds")),
            radiant_score=_int(raw.get("radiant_score")),
            dire_score=_int(raw.get("dire_score")),
            picks=list(raw.get("picks") or raw.get("picks_bans") or []),
            players=players,
            radiant_players=[player.to_dict() for player in players if player.team_id == radiant_team_id],
            dire_players=[player.to_dict() for player in players if player.team_id == dire_team_id],
            final_draft=final_draft,
            roles={int(player.account_id): player.role for player in players if player.account_id and player.role},
            lanes={int(player.account_id): player.lane for player in players if player.account_id and player.lane},
            data_sources=[source],
            missing_fields=missing,
            raw_source_paths={source: raw_path} if raw_path else {},
        )
        validation = validate_normalized_match(base)
        return NormalizedProMatch.from_dict(
            {
                **base.to_dict(),
                "eligible_for_training": validation.is_valid_for_training,
                "is_valid_for_training": validation.is_valid_for_training,
                "training_exclusion_reasons": validation.critical_errors,
                "validation_errors": validation.critical_errors,
                "validation_warnings": validation.warnings,
                "missing_fields": validation.missing_fields,
                "quality_score": validation.quality_score,
                "data_quality_score": validation.quality_score,
            }
        )


class SourceMerger:
    def merge(self, matches: list[NormalizedProMatch]) -> list[NormalizedProMatch]:
        by_id: dict[int, NormalizedProMatch] = {}
        for match in matches:
            existing = by_id.get(match.match_id)
            if existing is None:
                by_id[match.match_id] = match
                continue
            source_conflicts = [*existing.source_conflicts]
            if existing.winner_team_id and match.winner_team_id and existing.winner_team_id != match.winner_team_id:
                source_conflicts.append("winner_team_id conflict")
            if existing.radiant_team_id and match.radiant_team_id and existing.radiant_team_id != match.radiant_team_id:
                source_conflicts.append("radiant_team_id conflict")
            if existing.dire_team_id and match.dire_team_id and existing.dire_team_id != match.dire_team_id:
                source_conflicts.append("dire_team_id conflict")
            base = match if _match_completeness(match) > _match_completeness(existing) else existing
            other = existing if base is match else match
            merged = {
                **base.to_dict(),
                "source_ids": {**existing.source_ids, **match.source_ids},
                "data_sources": sorted(set([*existing.data_sources, *match.data_sources])),
                "source_conflicts": sorted(set(source_conflicts)),
                "raw_source_paths": {**existing.raw_source_paths, **match.raw_source_paths},
                "patch": base.patch or other.patch,
                "tournament_name": base.tournament_name or other.tournament_name,
                "league_id": base.league_id or other.league_id,
                "tournament_id": base.tournament_id or other.tournament_id,
            }
            by_id[match.match_id] = NormalizedProMatch.from_dict(merged)
        return list(by_id.values())


class MatchIngestionService:
    def __init__(self, database: "ProMatchDatabase") -> None:
        self.database = database

    def ingest(self, providers: list[DataProvider]) -> dict[str, Any]:
        added = 0
        duplicates = 0
        source_errors: dict[str, str] = {}
        for provider in providers:
            try:
                raws = provider.fetch_recent()
            except Exception as exc:
                source_errors[provider.name] = str(exc)
                continue
            for raw in raws:
                result = self.database.add_raw(provider.name, raw)
                added += int(result["saved"])
                duplicates += int(result["duplicate"])
        status = self.database.status_fast()
        status["last_update_progress"] = {
            "сохранено": added,
            "дублей": duplicates,
            "ошибок": sum(1 for _ in source_errors),
            "пригодно_для_обучения": status.get("eligible_for_training", 0),
            "не_пригодно_для_обучения": status.get("excluded_from_training", 0),
        }
        return {"added_or_updated": added, "duplicates": duplicates, "source_errors": source_errors, "status": status}


class MatchUpdateScheduler:
    def __init__(self, ingestion: MatchIngestionService, registry: DataSourceRegistry) -> None:
        self.ingestion = ingestion
        self.registry = registry

    def run_manual_update(self) -> dict[str, Any]:
        return self.ingestion.ingest(self.registry.configured())


class ProMatchDatabase:
    def __init__(self, root: str | Path = "data/pro_database", registry: DataSourceRegistry | None = None) -> None:
        self.root = Path(root)
        self.raw = RawDataStorage(self.root / "raw")
        self.processed = ProcessedFeatureStorage(self.root / "processed")
        self.normalized = self.processed
        self.training = ProcessedFeatureStorage(self.root / "training")
        self.rejected = ProcessedFeatureStorage(self.root / "rejected")
        self.normalizer = MatchNormalizer()
        self.deduplicator = MatchDeduplicator()
        self.merger = SourceMerger()
        self.registry = registry or DataSourceRegistry()
        self.reporter = DataQualityReporter()

    def add_raw(self, source: str, raw: dict[str, Any]) -> dict[str, bool]:
        source_id = str(raw.get("match_id") or raw.get("id") or int(time.time() * 1000))
        path = self.raw.save(source, source_id, raw)
        match = self.normalizer.normalize(raw, source, path)
        duplicate = any(item.match_id == match.match_id for item in self.processed.load_all())
        existing = [item for item in self.processed.load_all() if item.match_id != match.match_id]
        merged = self.merger.merge([*existing, match])
        for row in self.deduplicator.deduplicate(merged):
            validation = validate_normalized_match(row)
            row = NormalizedProMatch.from_dict(
                {
                    **row.to_dict(),
                    "eligible_for_training": validation.is_valid_for_training,
                    "is_valid_for_training": validation.is_valid_for_training,
                    "training_exclusion_reasons": validation.critical_errors,
                    "validation_errors": validation.critical_errors,
                    "validation_warnings": validation.warnings,
                    "missing_fields": validation.missing_fields,
                    "quality_score": validation.quality_score,
                    "data_quality_score": validation.quality_score,
                }
            )
            self.processed.save_match(row)
            if row.is_valid_for_training:
                self.training.save_match(row)
            else:
                self.rejected.save_rejected(row)
        return {"saved": True, "duplicate": duplicate}

    def existing_match_ids(self) -> set[int]:
        # Дёшево: читаем только имена файлов, не парсим содержимое.
        ids: set[int] = set()
        for path in self.processed.root.glob("*.json"):
            if path.stem.isdigit():
                ids.add(int(path.stem))
        return ids

    def add_match_fast(self, source: str, raw: dict[str, Any]) -> dict[str, bool]:
        """Быстрый однопроходный ингест (O(1) на матч) для массового сбора.

        В отличие от add_raw не перечитывает и не сливает всю базу на каждом
        матче (это было O(N^2) и делало сбор 10k+ практически невозможным).
        Мультиисточниковый merge здесь не выполняется — он не нужен при сборе
        из одного источника; для слияния провайдеров остаётся add_raw.
        """
        source_id = str(raw.get("match_id") or raw.get("id") or int(time.time() * 1000))
        path = self.raw.save(source, source_id, raw)
        match = self.normalizer.normalize(raw, source, path)
        validation = validate_normalized_match(match)
        row = NormalizedProMatch.from_dict(
            {
                **match.to_dict(),
                "eligible_for_training": validation.is_valid_for_training,
                "is_valid_for_training": validation.is_valid_for_training,
                "training_exclusion_reasons": validation.critical_errors,
                "validation_errors": validation.critical_errors,
                "validation_warnings": validation.warnings,
                "missing_fields": validation.missing_fields,
                "quality_score": validation.quality_score,
                "data_quality_score": validation.quality_score,
            }
        )
        self.processed.save_match(row)
        if row.is_valid_for_training:
            self.training.save_match(row)
        else:
            self.rejected.save_rejected(row)
        return {"saved": True, "valid": row.is_valid_for_training}

    def matches(self) -> list[NormalizedProMatch]:
        return self.deduplicator.deduplicate(self.processed.load_all())

    def status(self) -> dict[str, Any]:
        payload = self.reporter.report_database(self.matches(), self.registry)
        payload["valid_training_matches"] = len(self.training.load_all())
        payload["rejected_matches"] = len(self.rejected.load_all())
        return payload

    def status_fast(self) -> dict[str, Any]:
        """Быстрый статус для UI: считает файлы без полной загрузки JSON-базы."""
        processed_count = _count_json_files(self.processed.root)
        training_count = _count_json_files(self.training.root)
        rejected_count = _count_json_files(self.rejected.root)
        raw_count = _count_raw_files(self.raw.root)
        enrichment = _sample_enrichment(self.training.root)
        total = processed_count
        eligible = training_count
        excluded = rejected_count if rejected_count else max(0, total - eligible)
        score = 100
        warnings: list[str] = []
        if total < TARGET_MIN_PRO_MATCHES:
            score -= 35
            warnings.append("База не достигла минимального целевого размера 10 000 матчей. Результаты предварительные.")
        if total and eligible / max(1, total) < 0.75:
            score -= 15
            warnings.append("Много матчей исключено из обучающего датасета.")
        source_payload = self.registry.to_dict()
        if source_payload.get("not_configured_sources"):
            score -= 10
            warnings.append("Часть источников не настроена; недоступны роли, линии, рынок или составы.")
        if enrichment["sample_size"] and enrichment["roles_ratio"] < 0.5:
            score -= 10
            warnings.append("В обучающей базе почти нет подтвержденных ролей игроков.")
        if enrichment["sample_size"] and enrichment["lanes_ratio"] < 0.5:
            score -= 10
            warnings.append("В обучающей базе почти нет подтвержденных линий игроков.")
        if enrichment["sample_size"] and enrichment["market_ratio"] < 0.2:
            score -= 5
            warnings.append("В базе почти нет коэффициентов букмекеров; рыночный baseline ограничен.")
        return {
            "total_matches": total,
            "target_min_matches": TARGET_MIN_PRO_MATCHES,
            "target_ideal_matches": TARGET_IDEAL_PRO_MATCHES,
            "eligible_for_training": eligible,
            "excluded_from_training": excluded,
            "valid_training_matches": training_count,
            "rejected_matches": rejected_count,
            "processed_matches": processed_count,
            "raw_matches": raw_count,
            "data_version": "pro-db-v1",
            "last_updated": _latest_mtime(self.processed.root, self.training.root, self.rejected.root),
            "score": max(0, score),
            "warnings": warnings,
            "top_validation_errors": [],
            "top_validation_warnings": [],
            "enrichment_coverage": enrichment,
            "enrichment_ready": enrichment["sample_size"] == 0 or (enrichment["roles_ratio"] >= 0.5 and enrichment["lanes_ratio"] >= 0.5),
            "status_mode": "fast",
            **source_payload,
        }

    def rejected_matches(self) -> list[NormalizedProMatch]:
        return self.rejected.load_all()


def default_providers() -> list[DataProvider]:
    from .providers import OpenDotaProvider

    return [
        OpenDotaProvider(),
        NotConfiguredProvider("valve_steam", ["официальные match details"]),
        NotConfiguredProvider("liquipedia", ["сверка турниров, составов и матчей"]),
    ]


def missing_item(field_name: str, module: str, severity: str, why: str, fix: str, source: str = "дополнительный источник") -> dict[str, Any]:
    return {
        "missing_field": field_name,
        "affected_module": module,
        "severity": severity,
        "why_it_matters": why,
        "required_source": source,
        "suggested_fix": fix,
        "can_prediction_continue": severity != "critical",
        "should_exclude_feature": severity in {"high", "critical"},
    }


def _count_json_files(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(1 for path in root.glob("*.json") if path.is_file())


def _count_raw_files(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(1 for path in root.rglob("*") if path.is_file() and path.suffix in {".json", ".gz"})


def _latest_mtime(*roots: Path) -> int | None:
    latest = 0.0
    for root in roots:
        if not root.exists():
            continue
        for path in root.glob("*.json"):
            if path.is_file():
                try:
                    latest = max(latest, path.stat().st_mtime)
                except OSError:
                    continue
    return int(latest) if latest else None


def _sample_enrichment(root: Path, limit: int = 200) -> dict[str, Any]:
    paths = [path for path in sorted(root.glob("*.json"))[:limit] if path.is_file()]
    if not paths:
        return {"sample_size": 0, "roles_ratio": 0.0, "lanes_ratio": 0.0, "market_ratio": 0.0}
    roles = 0
    lanes = 0
    market = 0
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        players = payload.get("players") if isinstance(payload, dict) else []
        if isinstance(players, list) and sum(1 for player in players if isinstance(player, dict) and player.get("role")) >= 10:
            roles += 1
        if isinstance(players, list) and sum(1 for player in players if isinstance(player, dict) and player.get("lane")) >= 10:
            lanes += 1
        report = payload.get("data_quality_report") if isinstance(payload, dict) else {}
        if isinstance(report, dict) and report.get("market"):
            market += 1
    sample_size = len(paths)
    return {
        "sample_size": sample_size,
        "roles_ratio": roles / sample_size,
        "lanes_ratio": lanes / sample_size,
        "market_ratio": market / sample_size,
    }


def _players(raw: dict[str, Any]) -> list[NormalizedPlayerInMatch]:
    rows = raw.get("players")
    if not isinstance(rows, list):
        return []
    result: list[NormalizedPlayerInMatch] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        result.append(
            NormalizedPlayerInMatch(
                account_id=_int(row.get("account_id")),
                player_name=_text(row.get("name") or row.get("player_name") or row.get("personaname")),
                team_id=_int(row.get("team_id")),
                team_name=_text(row.get("team_name")),
                hero_id=_int(row.get("hero_id")),
                hero_name=_text(row.get("hero_name")),
                role=_text(row.get("role")),
                role_source=_text(row.get("role_source")),
                role_confidence=float(row.get("role_confidence", 0) or 0),
                lane=_text(row.get("lane")),
                lane_source=_text(row.get("lane_source")),
                lane_confidence=float(row.get("lane_confidence", 0) or 0),
                kills=_int(row.get("kills")),
                deaths=_int(row.get("deaths")),
                assists=_int(row.get("assists")),
                gpm=_int(row.get("gpm") or row.get("gold_per_min")),
                xpm=_int(row.get("xpm") or row.get("xp_per_min")),
                net_worth=_int(row.get("net_worth")),
                hero_damage=_int(row.get("hero_damage")),
                tower_damage=_int(row.get("tower_damage")),
                healing=_int(row.get("healing") or row.get("hero_healing")),
                available_fields=[key for key, value in row.items() if value not in (None, "")],
                missing_fields=[key for key in ("account_id", "hero_id", "role", "lane") if row.get(key) in (None, "", 0)],
                source_confidence=float(row.get("source_confidence", 0) or 0),
            )
        )
    return result


def _final_draft(players: list[NormalizedPlayerInMatch], radiant_team_id: int | None = None, dire_team_id: int | None = None, raw: dict[str, Any] | None = None) -> dict[str, list[int]]:
    raw = raw or {}
    explicit = raw.get("final_draft")
    if isinstance(explicit, dict):
        radiant = _hero_list(explicit.get("radiant") or explicit.get("radiant_heroes"))
        dire = _hero_list(explicit.get("dire") or explicit.get("dire_heroes"))
        if radiant or dire:
            return {"radiant": radiant, "dire": dire}
    radiant = [player.hero_id for player in players if player.hero_id and radiant_team_id and player.team_id == radiant_team_id]
    dire = [player.hero_id for player in players if player.hero_id and dire_team_id and player.team_id == dire_team_id]
    if len(radiant) == 5 and len(dire) == 5:
        return {"radiant": radiant, "dire": dire}
    hero_ids = [player.hero_id for player in players if player.hero_id]
    return {"radiant": hero_ids[:5], "dire": hero_ids[5:10]} if len(hero_ids) >= 10 else {}


def _hero_list(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    return [parsed for item in value if (parsed := _int(item)) is not None]


def _draft_side(final_draft: dict[str, list[int]], side: str) -> list[int]:
    heroes = final_draft.get(side) or final_draft.get(f"{side}_heroes") or []
    if side == "radiant" and not heroes and "heroes" in final_draft:
        heroes = final_draft.get("heroes", [])[:5]
    if side == "dire" and not heroes and "heroes" in final_draft:
        heroes = final_draft.get("heroes", [])[5:10]
    return [hero for hero in heroes if hero]


def _winner_from_fields(radiant_win: bool | None, radiant_team_id: int | None, dire_team_id: int | None, fallback: int | None) -> int | None:
    if radiant_win is True and radiant_team_id:
        return radiant_team_id
    if radiant_win is False and dire_team_id:
        return dire_team_id
    return fallback


def _winner_side(match: NormalizedProMatch) -> str | None:
    if match.winner_side in {"radiant", "dire"}:
        return match.winner_side
    if match.winner_team_id and match.radiant_team_id and match.winner_team_id == match.radiant_team_id:
        return "radiant"
    if match.winner_team_id and match.dire_team_id and match.winner_team_id == match.dire_team_id:
        return "dire"
    if match.radiant_win is True:
        return "radiant"
    if match.radiant_win is False:
        return "dire"
    return None


def _confirmed_player_roles(match: NormalizedProMatch) -> int:
    return sum(1 for player in match.players if player.role and player.role_confidence >= 0.6)


def _confirmed_player_lanes(match: NormalizedProMatch) -> int:
    return sum(1 for player in match.players if player.lane and player.lane_confidence >= 0.6)


def _bool_or_none(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def _match_completeness(match: NormalizedProMatch) -> int:
    score = 0
    for field_name in ("match_id", "start_time", "radiant_team_id", "dire_team_id", "winner_team_id"):
        score += 10 if getattr(match, field_name) not in (None, "", 0) else 0
    score += min(20, len(match.players) * 2)
    score += 20 if len(_draft_side(match.final_draft, "radiant")) == 5 and len(_draft_side(match.final_draft, "dire")) == 5 else 0
    score += 5 if match.patch else 0
    score += 5 if match.tournament_name or match.league_id else 0
    return score


def _missing_fields(payload: dict[str, Any]) -> list[str]:
    return [key for key, value in payload.items() if value in (None, "", [], {})]


def _top_items(values: list[str]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return [{"item": item, "count": count} for item, count in sorted(counts.items(), key=lambda pair: pair[1], reverse=True)[:10]]


def _int(value: Any) -> int | None:
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return parsed if parsed != 0 else None


def _text(value: Any) -> str:
    return str(value or "").strip()
