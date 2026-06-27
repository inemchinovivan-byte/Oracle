from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..ai_analysis import AIConfig, build_ai_input, run_ai_analysis
from ..config import load_model_config
from ..context import lane_data_criterion, market_odds_criterion, player_hero_comfort_criterion, roster_stability_criterion
from ..draft import parse_draft
from ..external_context import parse_external_context
from ..hero_stats import HeroStatsDataset
from ..market.odds import OddinOddsClient, TheOddsApiClient
from ..models import Criterion, MatchRecord, PlayerHeroPick, PredictionContext, TeamProfile
from ..opendota import OpenDotaClient, OpenDotaError
from ..predictor import PredictionInput, predict_match
from ..pro_database import ProMatchDatabase
from ..source_connections import SourceConnectionManager
from .matches import empty_lineups, lineups_are_full, lineups_from_match_detail, lineups_from_payload, optional_text, safe_int


@dataclass(frozen=True)
class PredictionServiceConfig:
    root_dir: Path
    app_support_dir: Path
    cache_dir: Path
    default_hero_stats: Path
    credentials_path: Path

    @classmethod
    def from_env(cls) -> "PredictionServiceConfig":
        root_dir = Path(os.environ.get("ORACLE_DOTA_ROOT", Path(__file__).resolve().parents[2]))
        app_support_dir = Path.home() / "Library" / "Application Support" / "Oracle Dota"
        cache_dir = Path(os.environ.get("ORACLE_DOTA_CACHE_DIR", app_support_dir / "opendota-cache"))
        return cls(
            root_dir=root_dir,
            app_support_dir=app_support_dir,
            cache_dir=cache_dir,
            default_hero_stats=root_dir / "data" / "hero_stats_patch.json",
            credentials_path=app_support_dir / "source_credentials.json",
        )


_FORECAST_CACHE: dict[str, Any] = {"engine": None, "model": None, "built_at": 0.0, "root_dir": ""}
_MARKET_CACHE: dict[str, Any] = {"items": {}, "ttl_seconds": 120}


def predict_from_payload(payload: dict[str, Any], config: PredictionServiceConfig | None = None) -> dict[str, Any]:
    config = config or PredictionServiceConfig.from_env()
    team_a_id = _required_int(payload, "team_a_id")
    team_b_id = _required_int(payload, "team_b_id")
    limit = safe_int(payload.get("limit"), 50)
    cache_ttl = safe_int(payload.get("cache_ttl"), 21_600)
    client = _client(config, cache_ttl)
    warnings: list[str] = []
    team_a = _get_team_profile_for_app(client, team_a_id, limit, optional_text(payload.get("team_a_name")), warnings)
    team_b = _get_team_profile_for_app(client, team_b_id, limit, optional_text(payload.get("team_b_name")), warnings)
    hero_stats_path = optional_text(payload.get("hero_stats_path"))
    weights_path = optional_text(payload.get("weights_path"))
    side_a = optional_text(payload.get("side_a")) or "unknown"
    draft_a = parse_draft(optional_text(payload.get("draft_a")))
    draft_b = parse_draft(optional_text(payload.get("draft_b")))
    draft_a_ids: list[int] | None = None
    draft_b_ids: list[int] | None = None
    picks_a: list[PlayerHeroPick] = []
    picks_b: list[PlayerHeroPick] = []
    match_id = safe_int(payload.get("match_id"), 0)
    supplied_lineups = lineups_from_payload(payload.get("lineups"))

    if lineups_are_full(supplied_lineups):
        lineups = supplied_lineups
        radiant_names = lineups["radiant"]["heroes"]
        dire_names = lineups["dire"]["heroes"]
        radiant_ids = lineups["radiant"]["hero_ids"]
        dire_ids = lineups["dire"]["hero_ids"]
        radiant_picks = lineups["radiant"]["picks"]
        dire_picks = lineups["dire"]["picks"]
        if side_a == "dire":
            if len(draft_a) < 5:
                draft_a = dire_names
            if len(draft_b) < 5:
                draft_b = radiant_names
            draft_a_ids, draft_b_ids = dire_ids, radiant_ids
            picks_a, picks_b = dire_picks, radiant_picks
        else:
            if len(draft_a) < 5:
                draft_a = radiant_names
            if len(draft_b) < 5:
                draft_b = dire_names
            draft_a_ids, draft_b_ids = radiant_ids, dire_ids
            picks_a, picks_b = radiant_picks, dire_picks
            if side_a == "unknown":
                side_a = "radiant"
        warnings.append("Драфт и связка игрок-герой автоматически загружены из live-данных матча.")
    elif match_id > 0:
        try:
            detail = client.get_match_detail(match_id)
            lineups = lineups_from_match_detail(detail)
        except OpenDotaError as exc:
            lineups = empty_lineups()
            warnings.append(f"OpenDota пока не отдал детали этой карты: {exc}. Использую доступные live/ручные данные.")
        radiant_names = lineups["radiant"]["heroes"]
        dire_names = lineups["dire"]["heroes"]
        radiant_ids = lineups["radiant"]["hero_ids"]
        dire_ids = lineups["dire"]["hero_ids"]
        radiant_picks = lineups["radiant"]["picks"]
        dire_picks = lineups["dire"]["picks"]
        if len(radiant_names) == 5 and len(dire_names) == 5:
            if side_a == "dire":
                if len(draft_a) < 5:
                    draft_a = dire_names
                if len(draft_b) < 5:
                    draft_b = radiant_names
                draft_a_ids, draft_b_ids = dire_ids, radiant_ids
                picks_a, picks_b = dire_picks, radiant_picks
            else:
                if len(draft_a) < 5:
                    draft_a = radiant_names
                if len(draft_b) < 5:
                    draft_b = dire_names
                draft_a_ids, draft_b_ids = radiant_ids, dire_ids
                picks_a, picks_b = radiant_picks, dire_picks
                if side_a == "unknown":
                    side_a = "radiant"
            warnings.append("Драфт и связка игрок-герой автоматически загружены из деталей матча.")
        else:
            warnings.append("OpenDota пока не отдал полный драфт этой карты; драфтовая аналитика может быть неполной.")

    odds_a = _safe_float(payload.get("odds_a"))
    odds_b = _safe_float(payload.get("odds_b"))
    market_snapshot = None
    if odds_a is None or odds_b is None:
        market_snapshot = _market_snapshot_for_prediction(config, match_id, team_a.name, team_b.name, warnings)
        if market_snapshot and market_snapshot.odds_a and market_snapshot.odds_b:
            odds_a = market_snapshot.odds_a
            odds_b = market_snapshot.odds_b

    extra_criteria = _context_criteria(client, team_a, team_b, picks_a, picks_b, odds_a, odds_b, warnings)
    context = _prediction_context_from_payload(
        payload=payload,
        team_a_id=team_a_id,
        team_b_id=team_b_id,
        match_id=match_id,
        side_a=side_a,
        draft_a=draft_a,
        draft_b=draft_b,
        picks_a=picks_a,
        picks_b=picks_b,
        market_odds_available=odds_a is not None and odds_b is not None,
    )
    stats_engine, forecast_model = _forecast_assets(config)
    prediction = predict_match(
        PredictionInput(
            team_a=team_a,
            team_b=team_b,
            side_a=side_a,
            draft_a=draft_a,
            draft_b=draft_b,
            draft_a_ids=draft_a_ids,
            draft_b_ids=draft_b_ids,
            use_elo=bool(payload.get("use_elo", True)),
            config=load_model_config(weights_path),
            hero_stats=_load_hero_stats(config, hero_stats_path),
            extra_criteria=extra_criteria,
            context=context,
            team_a_picks=picks_a,
            team_b_picks=picks_b,
            stats_engine=stats_engine,
            forecast_model=forecast_model,
        )
    )
    prediction_payload = prediction.to_dict()
    prediction_payload["prediction_context"] = context.to_dict()
    prediction_payload["team_a_side"] = side_a if side_a in {"radiant", "dire"} else "unknown"
    prediction_payload["team_a_id"] = team_a_id
    prediction_payload["team_b_id"] = team_b_id
    if market_snapshot:
        prediction_payload["market_snapshot"] = market_snapshot.to_dict()
    if warnings:
        prediction_payload["notes"] = warnings + prediction_payload["notes"]
    external_context = parse_external_context(payload.get("external_context"))
    prediction_payload["external_context"] = [item.to_dict() for item in external_context]
    ai_config = AIConfig.from_sources(payload.get("ai_settings"))
    model_version = ((prediction_payload.get("ml_result") or {}).get("model_version")) or "heuristic-v1"
    ai_input = build_ai_input(prediction_payload, external_context, model_version=model_version)
    prediction_payload["ai_analysis"] = run_ai_analysis(ai_input, ai_config).to_dict()
    return {"prediction": prediction_payload}


def _forecast_assets(config: PredictionServiceConfig) -> tuple[Any, dict[str, Any] | None]:
    model_path = config.root_dir / "data" / "forecast_model.json"
    if not model_path.exists():
        return None, None
    now = time.time()
    cache_root = str(config.root_dir)
    if _FORECAST_CACHE["engine"] is not None and _FORECAST_CACHE.get("root_dir") == cache_root and now - _FORECAST_CACHE["built_at"] < 3600:
        return _FORECAST_CACHE["engine"], _FORECAST_CACHE["model"]
    try:
        from ..training_pipeline import StatsEngine

        with model_path.open("r", encoding="utf-8") as handle:
            model = json.load(handle)
        engine = StatsEngine.from_pro_database(ProMatchDatabase(config.root_dir / "data" / "pro_database"))
    except Exception:
        return None, None
    _FORECAST_CACHE.update({"engine": engine, "model": model, "built_at": now, "root_dir": cache_root})
    return engine, model


def _market_snapshot_for_prediction(config: PredictionServiceConfig, match_id: int, team_a_name: str, team_b_name: str, warnings: list[str]) -> Any | None:
    manager = _source_manager(config)
    cache_key = f"{team_a_name.strip().lower()}::{team_b_name.strip().lower()}"
    cached = (_MARKET_CACHE.get("items") or {}).get(cache_key)
    now = time.time()
    if cached and now - float(cached.get("cached_at") or 0) < float(_MARKET_CACHE.get("ttl_seconds") or 120):
        snapshot = cached.get("snapshot")
        if snapshot:
            provider = getattr(snapshot, "provider", "рынка")
            warnings.append(f"Коэффициенты рынка взяты из короткого локального кэша: {provider}.")
            return snapshot
    oddin_snapshot = _oddin_market_snapshot(manager, match_id, team_a_name, team_b_name, warnings)
    if oddin_snapshot and oddin_snapshot.odds_a and oddin_snapshot.odds_b:
        (_MARKET_CACHE.setdefault("items", {}))[cache_key] = {"cached_at": now, "snapshot": oddin_snapshot}
        return oddin_snapshot
    try:
        key = manager.credential_store.get_secret("the_odds_api", "THE_ODDS_API_KEY")
    except Exception:
        key = None
    if not key:
        warnings.append("The Odds API key не сохранён: запасной рынок не был загружен автоматически.")
        return None
    try:
        snapshot = TheOddsApiClient(key).snapshot_for_match(match_id, team_a_name, team_b_name)
    except Exception as exc:
        warnings.append(f"The Odds API не отдал коэффициенты: {exc}. Рынок не влияет на прогноз.")
        return None
    if not snapshot or not snapshot.odds_a or not snapshot.odds_b:
        warnings.append("The Odds API не нашёл подходящий Dota 2 рынок для этих команд.")
        return None
    warnings.append(
        f"Коэффициенты рынка загружены автоматически через The Odds API: {snapshot.odds_a:.2f} vs {snapshot.odds_b:.2f}, "
        f"букмекеров: {snapshot.bookmaker_count}."
    )
    (_MARKET_CACHE.setdefault("items", {}))[cache_key] = {"cached_at": now, "snapshot": snapshot}
    return snapshot


def _oddin_market_snapshot(manager: SourceConnectionManager, match_id: int, team_a_name: str, team_b_name: str, warnings: list[str]) -> Any | None:
    try:
        key = manager.credential_store.get_secret("oddin_gg", "ODDIN_API_KEY")
        endpoint = manager.credential_store.get_secret("oddin_gg", "ODDIN_API_URL")
    except Exception:
        key = None
        endpoint = None
    if not key and not endpoint:
        warnings.append("Oddin.gg не настроен: основной market provider пропущен.")
        return None
    if not key or not endpoint:
        warnings.append("Oddin.gg настроен не полностью: нужен token и endpoint odds feed.")
        return None
    try:
        snapshot = OddinOddsClient(key, endpoint).snapshot_for_match(match_id, team_a_name, team_b_name)
    except Exception as exc:
        warnings.append(f"Oddin.gg не отдал коэффициенты: {exc}. Пробую запасной рынок.")
        return None
    if not snapshot or not snapshot.odds_a or not snapshot.odds_b:
        warnings.append("Oddin.gg не нашёл подходящий Dota 2 рынок для этих команд. Пробую запасной рынок.")
        return None
    warnings.append(
        f"Коэффициенты рынка загружены автоматически через Oddin.gg: {snapshot.odds_a:.2f} vs {snapshot.odds_b:.2f}, "
        f"источников: {snapshot.bookmaker_count}."
    )
    return snapshot


def _prediction_context_from_payload(
    payload: dict[str, Any],
    team_a_id: int,
    team_b_id: int,
    match_id: int,
    side_a: str,
    draft_a: list[str],
    draft_b: list[str],
    picks_a: list[PlayerHeroPick],
    picks_b: list[PlayerHeroPick],
    market_odds_available: bool,
) -> PredictionContext:
    draft_available = bool(draft_a or draft_b)
    draft_complete = len(draft_a) >= 5 and len(draft_b) >= 5
    return PredictionContext(
        target_match_id=match_id or safe_int(payload.get("target_match_id"), 0) or None,
        target_start_time=safe_int(payload.get("target_start_time"), 0) or None,
        prediction_timestamp=safe_int(payload.get("prediction_timestamp"), 0) or int(time.time()),
        patch=optional_text(payload.get("patch")),
        league_id=safe_int(payload.get("league_id"), 0) or None,
        league_tier=optional_text(payload.get("league_tier")),
        series_type=optional_text(payload.get("series_type")),
        radiant_team_id=safe_int(payload.get("radiant_team_id"), 0) or None,
        dire_team_id=safe_int(payload.get("dire_team_id"), 0) or None,
        team_a_id=team_a_id,
        team_b_id=team_b_id,
        side_assignment_known=side_a in {"radiant", "dire"},
        draft_available=draft_available,
        draft_complete=draft_complete,
        lineups_known=bool(picks_a and picks_b),
        market_odds_available=market_odds_available,
        match_status=optional_text(payload.get("match_status")),
    )


def _get_team_profile_for_app(
    client: OpenDotaClient,
    team_id: int,
    limit: int,
    display_name: str | None,
    warnings: list[str],
) -> TeamProfile:
    try:
        return client.get_team_profile(team_id, limit, display_name)
    except OpenDotaError as exc:
        profile = _profile_from_recent_pro_matches(client, team_id, limit, display_name)
        if profile.matches:
            warnings.append(
                f"OpenDota не отдал полную историю команды {profile.name}; "
                f"использована запасная выборка из {len(profile.matches)} последних pro-карт. Исходная ошибка: {exc}"
            )
            return profile
        raise


def _profile_from_recent_pro_matches(
    client: OpenDotaClient,
    team_id: int,
    limit: int,
    display_name: str | None,
) -> TeamProfile:
    pro_matches = client.get_pro_matches(max(80, limit * 4))
    matches: list[MatchRecord] = []
    inferred_name = display_name or f"Team {team_id}"
    for match in pro_matches:
        if match.radiant_team_id == team_id:
            inferred_name = display_name or match.radiant_name
            matches.append(MatchRecord(match.match_id, team_id, inferred_name, match.dire_team_id, match.dire_name, True, match.radiant_win, match.duration_seconds, match.start_time))
        elif match.dire_team_id == team_id:
            inferred_name = display_name or match.dire_name
            matches.append(MatchRecord(match.match_id, team_id, inferred_name, match.radiant_team_id, match.radiant_name, False, not match.radiant_win, match.duration_seconds, match.start_time))
        if len(matches) >= limit:
            break
    return TeamProfile(team_id=team_id, name=inferred_name, matches=matches)


def _context_criteria(
    client: OpenDotaClient,
    team_a: TeamProfile,
    team_b: TeamProfile,
    picks_a: list[PlayerHeroPick],
    picks_b: list[PlayerHeroPick],
    odds_a: float | None,
    odds_b: float | None,
    warnings: list[str],
) -> list[Criterion]:
    criteria: list[Criterion] = [market_odds_criterion(odds_a, odds_b)]
    if picks_a and picks_b:
        recent_a_details = _recent_team_match_details(client, team_a, warnings)
        recent_b_details = _recent_team_match_details(client, team_b, warnings)
        fallback_rows = _hero_rows_from_recent_team_details([*picks_a, *picks_b], [*recent_a_details, *recent_b_details])
        hero_rows = _player_hero_rows(client, [*picks_a, *picks_b], warnings)
        _merge_missing_hero_rows(hero_rows, fallback_rows)
        criteria.append(player_hero_comfort_criterion(picks_a, picks_b, hero_rows))
        criteria.append(lane_data_criterion(picks_a, picks_b))
        recent_a = _recent_roster_account_ids_from_details(recent_a_details)
        recent_b = _recent_roster_account_ids_from_details(recent_b_details)
        criteria.append(roster_stability_criterion(picks_a, picks_b, recent_a, recent_b))
    return criteria


def _player_hero_rows(client: OpenDotaClient, picks: list[PlayerHeroPick], warnings: list[str]) -> dict[int, list[dict[str, Any]]]:
    rows: dict[int, list[dict[str, Any]]] = {}
    failures: list[str] = []
    old_timeout = client.request_timeout_seconds
    client.request_timeout_seconds = 5
    try:
        for pick in picks:
            if pick.account_id <= 0 or pick.account_id in rows:
                continue
            try:
                rows[pick.account_id] = client.get_player_heroes(pick.account_id)
            except OpenDotaError:
                rows[pick.account_id] = []
                failures.append(pick.player_name)
    finally:
        client.request_timeout_seconds = old_timeout
    if failures:
        shown = ", ".join(failures[:4])
        suffix = "" if len(failures) <= 4 else f" и ещё {len(failures) - 4}"
        warnings.append(
            f"OpenDota не отдал историю героев для {len(failures)} игрок(ов): {shown}{suffix}. "
            "Критерий комфорта будет нейтральным или неполным."
        )
    return rows


def _recent_team_match_details(
    client: OpenDotaClient,
    team: TeamProfile,
    warnings: list[str],
    limit: int = 8,
) -> list[tuple[MatchRecord, dict[str, Any]]]:
    details: list[tuple[MatchRecord, dict[str, Any]]] = []
    failures = 0
    for match in team.matches[:limit]:
        if match.match_id <= 0:
            continue
        try:
            detail = client.get_match_detail(match.match_id)
        except OpenDotaError:
            failures += 1
            continue
        details.append((match, detail))
    if failures and not details:
        warnings.append(f"Не удалось проверить состав и комфорт {team.name}: OpenDota не отдал детали последних карт.")
    return details


def _recent_roster_account_ids_from_details(details: list[tuple[MatchRecord, dict[str, Any]]]) -> dict[int, int]:
    account_ids: dict[int, int] = {}
    for match, detail in details:
        lineups = lineups_from_match_detail(detail)
        side = "radiant" if match.radiant else "dire"
        for pick in lineups[side]["picks"]:
            if pick.account_id > 0:
                account_ids[pick.account_id] = account_ids.get(pick.account_id, 0) + 1
    return account_ids


def _hero_rows_from_recent_team_details(
    current_picks: list[PlayerHeroPick],
    details: list[tuple[MatchRecord, dict[str, Any]]],
) -> dict[int, list[dict[str, Any]]]:
    current_ids = {pick.account_id for pick in current_picks if pick.account_id > 0}
    counters: dict[tuple[int, int], dict[str, int]] = {}
    for match, detail in details:
        lineups = lineups_from_match_detail(detail)
        side = "radiant" if match.radiant else "dire"
        for pick in lineups[side]["picks"]:
            if pick.account_id not in current_ids or pick.hero_id <= 0:
                continue
            key = (pick.account_id, pick.hero_id)
            row = counters.setdefault(key, {"hero_id": pick.hero_id, "games": 0, "win": 0})
            row["games"] += 1
            if match.won:
                row["win"] += 1
    rows: dict[int, list[dict[str, Any]]] = {}
    for (account_id, _hero_id), row in counters.items():
        rows.setdefault(account_id, []).append(dict(row))
    return rows


def _merge_missing_hero_rows(target: dict[int, list[dict[str, Any]]], fallback: dict[int, list[dict[str, Any]]]) -> None:
    for account_id, fallback_rows in fallback.items():
        existing = target.setdefault(account_id, [])
        existing_hero_ids = {int(row.get("hero_id", 0) or 0) for row in existing}
        for row in fallback_rows:
            if int(row.get("hero_id", 0) or 0) not in existing_hero_ids:
                existing.append(row)


def _client(config: PredictionServiceConfig, cache_ttl: int = 21_600) -> OpenDotaClient:
    return OpenDotaClient(cache_dir=config.cache_dir, cache_ttl_seconds=cache_ttl, use_cache=True)


def _source_manager(config: PredictionServiceConfig) -> SourceConnectionManager:
    return SourceConnectionManager(config.root_dir / "data" / "pro_database", config.credentials_path)


def _load_hero_stats(config: PredictionServiceConfig, path: str | None) -> HeroStatsDataset | None:
    if path:
        return HeroStatsDataset.from_file(path)
    if config.default_hero_stats.exists():
        return HeroStatsDataset.from_file(config.default_hero_stats)
    return None


def _required_int(payload: dict[str, Any], key: str) -> int:
    value = safe_int(payload.get(key), 0)
    if value <= 0:
        raise ValueError(f"{key} is required.")
    return value


def _safe_float(value: Any) -> float | None:
    text = str(value or "").strip().replace(",", ".")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None
