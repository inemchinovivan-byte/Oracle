from __future__ import annotations

import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .ai_analysis import AIConfig, build_ai_input, check_ai_connection, run_ai_analysis
from .config import ConfigError, load_model_config
from .context import (
    lane_data_criterion,
    market_odds_criterion,
    player_hero_comfort_criterion,
    roster_stability_criterion,
)
from .draft import hero_names_from_ids, parse_draft
from .external_context import parse_external_context
from .hero_stats import HeroStatsDataset
from .models import Criterion, MatchRecord, PlayerHeroPick, PredictionContext, TeamProfile
from .opendota import OpenDotaClient, OpenDotaError
from .predictor import PredictionInput, predict_match
from .pro_database import MatchIngestionService, MatchUpdateScheduler, ProMatchDatabase
from .report_export import export_prediction_json, export_prediction_markdown


ROOT_DIR = Path(os.environ.get("ORACLE_DOTA_ROOT", Path(__file__).resolve().parent.parent))
APP_SUPPORT_DIR = Path.home() / "Library" / "Application Support" / "Oracle Dota"
DEFAULT_CACHE_DIR = Path(os.environ.get("ORACLE_DOTA_CACHE_DIR", APP_SUPPORT_DIR / "opendota-cache"))
DEFAULT_HERO_STATS = ROOT_DIR / "data" / "hero_stats_patch.json"


class OracleWebServer(ThreadingHTTPServer):
    daemon_threads = True


class OracleRequestHandler(BaseHTTPRequestHandler):
    server_version = "OracleDota/0.1"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html(APP_HTML)
            return
        if parsed.path == "/api/matches":
            params = parse_qs(parsed.query)
            limit = _int_param(params, "limit", 30)
            self._handle_json(lambda: {"matches": _load_matches(limit)})
            return
        if parsed.path == "/api/match-detail":
            params = parse_qs(parsed.query)
            match_id = _int_param(params, "match_id", 0)
            self._handle_json(lambda: _load_match_detail_payload(match_id))
            return
        if parsed.path == "/api/ai-status":
            self._handle_json(lambda: check_ai_connection(AIConfig.from_sources()))
            return
        if parsed.path == "/api/database-status":
            self._handle_json(lambda: ProMatchDatabase(ROOT_DIR / "data" / "pro_database").status())
            return
        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/predict":
            self._handle_json(lambda: _predict_from_payload(self._read_json()))
            return
        if parsed.path == "/api/check-ai":
            self._handle_json(lambda: check_ai_connection(AIConfig.from_sources(self._read_json().get("ai_settings"))))
            return
        if parsed.path == "/api/export":
            self._handle_json(lambda: _export_from_payload(self._read_json()))
            return
        if parsed.path == "/api/update-database":
            self._handle_json(lambda: _update_database())
            return
        self._send_json({"error": "Not found"}, status=404)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _handle_json(self, handler: Any) -> None:
        try:
            payload = handler()
        except (OpenDotaError, ConfigError, OSError, ValueError) as exc:
            self._send_json({"error": str(exc)}, status=400)
            return
        except Exception as exc:
            self._send_json({"error": f"Unexpected error: {exc}"}, status=500)
            return
        self._send_json(payload)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length).decode("utf-8")
        payload = json.loads(raw or "{}")
        if not isinstance(payload, dict):
            raise ValueError("Expected JSON object.")
        return payload

    def _send_html(self, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _load_matches(limit: int) -> list[dict[str, Any]]:
    client = _client()
    live_matches = _load_live_matches(limit)
    live_ids = {_safe_int(match.get("match_id"), 0) for match in live_matches}
    matches = client.get_pro_matches(limit)
    now = int(time.time())
    recent_matches = [
        {
            "match_id": match.match_id,
            "radiant_team_id": match.radiant_team_id,
            "dire_team_id": match.dire_team_id,
            "radiant_name": match.radiant_name,
            "dire_name": match.dire_name,
            "radiant_win": match.radiant_win,
            "duration_seconds": match.duration_seconds,
            "start_time": match.start_time,
            "status": _match_status(match.start_time, match.duration_seconds, now),
            "source": "OpenDota proMatches",
        }
        for match in matches
        if match.match_id not in live_ids
    ]
    return [*live_matches, *recent_matches][:limit]


def _load_live_matches(limit: int) -> list[dict[str, Any]]:
    client = OpenDotaClient(
        cache_dir=DEFAULT_CACHE_DIR,
        cache_ttl_seconds=20,
        use_cache=True,
        request_timeout_seconds=10,
    )
    payload = client.get_live_matches()
    matches: list[dict[str, Any]] = []
    for item in payload:
        normalized = _live_match_payload(item)
        if normalized is None:
            continue
        matches.append(normalized)
    matches.sort(key=lambda row: (_safe_int(row.get("league_id"), 0) <= 0, -_safe_int(row.get("sort_score"), 0)))
    return matches[:limit]


def _live_match_payload(item: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    match_id = _safe_int(item.get("match_id"), 0)
    if match_id <= 0:
        return None
    lineups = _lineups_from_live_match(item)
    radiant_team_id = _safe_int(item.get("team_id_radiant"), 0) or _team_id_from_lineup(lineups["radiant"]["players"])
    dire_team_id = _safe_int(item.get("team_id_dire"), 0) or _team_id_from_lineup(lineups["dire"]["players"])
    if radiant_team_id <= 0 or dire_team_id <= 0:
        return None
    radiant_name = (
        _optional_text(item.get("team_name_radiant"))
        or _team_name_from_lineup(lineups["radiant"]["players"])
        or f"Team {radiant_team_id}"
    )
    dire_name = (
        _optional_text(item.get("team_name_dire"))
        or _team_name_from_lineup(lineups["dire"]["players"])
        or f"Team {dire_team_id}"
    )
    duration_seconds = max(0, _safe_int(item.get("game_time"), 0))
    return {
        "match_id": match_id,
        "radiant_team_id": radiant_team_id,
        "dire_team_id": dire_team_id,
        "radiant_name": radiant_name,
        "dire_name": dire_name,
        "radiant_win": None,
        "duration_seconds": duration_seconds,
        "start_time": _safe_int(item.get("activate_time"), 0),
        "status": "live",
        "source": "OpenDota Live",
        "league_id": _safe_int(item.get("league_id"), 0),
        "series_id": _safe_int(item.get("series_id"), 0),
        "sort_score": _safe_int(item.get("sort_score"), 0),
        "radiant_score": _safe_int(item.get("radiant_score"), 0),
        "dire_score": _safe_int(item.get("dire_score"), 0),
        "radiant_lead": _safe_int(item.get("radiant_lead"), 0),
        "spectators": _safe_int(item.get("spectators"), 0),
        "lineups": _public_lineups(lineups),
    }


def _load_match_detail_payload(match_id: int) -> dict[str, Any]:
    if match_id <= 0:
        raise ValueError("Не указан match_id.")
    detail = _client().get_match_detail(match_id)
    lineups = _lineups_from_match_detail(detail)
    if not lineups["radiant"]["heroes"] and not lineups["dire"]["heroes"]:
        return {
            "match_id": match_id,
            "available": False,
            "message": "OpenDota пока не отдал драфт для этой карты. Попробуй обновить после начала пиков.",
            "lineups": _public_lineups(lineups),
        }
    return {
        "match_id": match_id,
        "available": len(lineups["radiant"]["heroes"]) == 5 and len(lineups["dire"]["heroes"]) == 5,
        "message": "Драфт и игроки загружены.",
        "lineups": _public_lineups(lineups),
    }


def _predict_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    team_a_id = _required_int(payload, "team_a_id")
    team_b_id = _required_int(payload, "team_b_id")
    limit = _safe_int(payload.get("limit"), 50)
    cache_ttl = _safe_int(payload.get("cache_ttl"), 21_600)
    client = _client(cache_ttl)
    warnings: list[str] = []
    team_a = _get_team_profile_for_app(client, team_a_id, limit, _optional_text(payload.get("team_a_name")), warnings)
    team_b = _get_team_profile_for_app(client, team_b_id, limit, _optional_text(payload.get("team_b_name")), warnings)
    hero_stats_path = _optional_text(payload.get("hero_stats_path"))
    weights_path = _optional_text(payload.get("weights_path"))
    side_a = _optional_text(payload.get("side_a")) or "unknown"
    draft_a = parse_draft(_optional_text(payload.get("draft_a")))
    draft_b = parse_draft(_optional_text(payload.get("draft_b")))
    draft_a_ids: list[int] | None = None
    draft_b_ids: list[int] | None = None
    picks_a: list[PlayerHeroPick] = []
    picks_b: list[PlayerHeroPick] = []
    match_id = _safe_int(payload.get("match_id"), 0)
    supplied_lineups = _lineups_from_payload(payload.get("lineups"))
    if _lineups_are_full(supplied_lineups):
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
            lineups = _lineups_from_match_detail(detail)
        except OpenDotaError as exc:
            lineups = _empty_lineups()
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
            hero_stats=_load_hero_stats(hero_stats_path),
            extra_criteria=extra_criteria,
            context=context,
            team_a_picks=picks_a,
            team_b_picks=picks_b,
        )
    )
    prediction_payload = prediction.to_dict()
    if warnings:
        prediction_payload["notes"] = warnings + prediction_payload["notes"]
    external_context = parse_external_context(payload.get("external_context"))
    prediction_payload["external_context"] = [item.to_dict() for item in external_context]
    ai_config = AIConfig.from_sources(payload.get("ai_settings"))
    ai_input = build_ai_input(prediction_payload, external_context, model_version="heuristic-v1")
    prediction_payload["ai_analysis"] = run_ai_analysis(ai_input, ai_config).to_dict()
    return {"prediction": prediction_payload}


def _export_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    prediction = payload.get("prediction")
    if not isinstance(prediction, dict):
        raise ValueError("prediction is required.")
    export_format = (_optional_text(payload.get("format")) or "markdown").lower()
    if export_format == "json":
        return {"format": "json", "content": export_prediction_json(prediction)}
    if export_format == "markdown":
        return {"format": "markdown", "content": export_prediction_markdown(prediction)}
    raise ValueError("Поддерживаются только markdown и json.")


def _update_database() -> dict[str, Any]:
    database = ProMatchDatabase(ROOT_DIR / "data" / "pro_database")
    scheduler = MatchUpdateScheduler(MatchIngestionService(database), database.registry)
    return scheduler.run_manual_update()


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
        target_match_id=match_id or _safe_int(payload.get("target_match_id"), 0) or None,
        target_start_time=_safe_int(payload.get("target_start_time"), 0) or None,
        prediction_timestamp=_safe_int(payload.get("prediction_timestamp"), 0) or int(time.time()),
        patch=_optional_text(payload.get("patch")),
        league_id=_safe_int(payload.get("league_id"), 0) or None,
        league_tier=_optional_text(payload.get("league_tier")),
        series_type=_optional_text(payload.get("series_type")),
        radiant_team_id=_safe_int(payload.get("radiant_team_id"), 0) or None,
        dire_team_id=_safe_int(payload.get("dire_team_id"), 0) or None,
        team_a_id=team_a_id,
        team_b_id=team_b_id,
        side_assignment_known=side_a in {"radiant", "dire"},
        draft_available=draft_available,
        draft_complete=draft_complete,
        lineups_known=bool(picks_a and picks_b),
        market_odds_available=market_odds_available,
        match_status=_optional_text(payload.get("match_status")),
    )


def _client(cache_ttl: int = 21_600) -> OpenDotaClient:
    return OpenDotaClient(
        cache_dir=DEFAULT_CACHE_DIR,
        cache_ttl_seconds=cache_ttl,
        use_cache=True,
    )


def _load_hero_stats(path: str | None) -> HeroStatsDataset | None:
    if path:
        return HeroStatsDataset.from_file(path)
    if DEFAULT_HERO_STATS.exists():
        return HeroStatsDataset.from_file(DEFAULT_HERO_STATS)
    return None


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
            matches.append(
                MatchRecord(
                    match_id=match.match_id,
                    team_id=team_id,
                    team_name=inferred_name,
                    opposing_team_id=match.dire_team_id,
                    opposing_team_name=match.dire_name,
                    radiant=True,
                    won=match.radiant_win,
                    duration_seconds=match.duration_seconds,
                    start_time=match.start_time,
                )
            )
        elif match.dire_team_id == team_id:
            inferred_name = display_name or match.dire_name
            matches.append(
                MatchRecord(
                    match_id=match.match_id,
                    team_id=team_id,
                    team_name=inferred_name,
                    opposing_team_id=match.radiant_team_id,
                    opposing_team_name=match.radiant_name,
                    radiant=False,
                    won=not match.radiant_win,
                    duration_seconds=match.duration_seconds,
                    start_time=match.start_time,
                )
            )
        if len(matches) >= limit:
            break
    return TeamProfile(team_id=team_id, name=inferred_name, matches=matches)


def _lineups_from_match_detail(detail: dict[str, Any]) -> dict[str, dict[str, Any]]:
    radiant_players: list[dict[str, Any]] = []
    dire_players: list[dict[str, Any]] = []
    players = detail.get("players")
    if isinstance(players, list):
        for player in players:
            if not isinstance(player, dict):
                continue
            hero_id = _safe_int(player.get("hero_id"), 0)
            if hero_id <= 0:
                continue
            row = {
                "player_name": _player_name(player),
                "account_id": _safe_int(player.get("account_id"), 0),
                "hero_id": hero_id,
                "hero_name": hero_names_from_ids([hero_id])[0],
                "slot": _safe_int(player.get("player_slot"), 0),
                "lane_role": _safe_int(player.get("lane_role"), 0),
            }
            if row["slot"] < 128:
                radiant_players.append(row)
            else:
                dire_players.append(row)
    return {
        "radiant": _lineup_side(radiant_players),
        "dire": _lineup_side(dire_players),
    }


def _lineups_from_live_match(match: dict[str, Any]) -> dict[str, dict[str, Any]]:
    radiant_players: list[dict[str, Any]] = []
    dire_players: list[dict[str, Any]] = []
    players = match.get("players")
    if isinstance(players, list):
        for player in players:
            if not isinstance(player, dict):
                continue
            hero_id = _safe_int(player.get("hero_id"), 0)
            if hero_id <= 0:
                continue
            team = _safe_int(player.get("team"), 0)
            team_slot = max(1, _safe_int(player.get("team_slot"), 1))
            row = {
                "player_name": _player_name(player),
                "account_id": _safe_int(player.get("account_id"), 0),
                "hero_id": hero_id,
                "hero_name": hero_names_from_ids([hero_id])[0],
                "slot": team_slot - 1 if team == 0 else 127 + team_slot,
                "lane_role": _safe_int(player.get("lane_role"), 0),
                "team_id": _safe_int(player.get("team_id"), 0),
                "team_name": _optional_text(player.get("team_name")) or "",
            }
            if team == 0:
                radiant_players.append(row)
            else:
                dire_players.append(row)
    return {
        "radiant": _lineup_side(radiant_players),
        "dire": _lineup_side(dire_players),
    }


def _lineups_from_payload(payload: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(payload, dict):
        return _empty_lineups()
    result: dict[str, dict[str, Any]] = {}
    for side in ("radiant", "dire"):
        side_payload = payload.get(side)
        players_payload = side_payload.get("players") if isinstance(side_payload, dict) else None
        players: list[dict[str, Any]] = []
        if isinstance(players_payload, list):
            for index, player in enumerate(players_payload):
                if not isinstance(player, dict):
                    continue
                hero_id = _safe_int(player.get("hero_id"), 0)
                if hero_id <= 0:
                    continue
                players.append(
                    {
                        "player_name": _player_name(player),
                        "account_id": _safe_int(player.get("account_id"), 0),
                        "hero_id": hero_id,
                        "hero_name": _optional_text(player.get("hero_name")) or hero_names_from_ids([hero_id])[0],
                        "slot": index if side == "radiant" else 128 + index,
                        "lane_role": _safe_int(player.get("lane_role"), 0),
                    }
                )
        result[side] = _lineup_side(players)
    return result


def _empty_lineups() -> dict[str, dict[str, Any]]:
    return {"radiant": _lineup_side([]), "dire": _lineup_side([])}


def _lineups_are_full(lineups: dict[str, dict[str, Any]]) -> bool:
    return len(lineups["radiant"]["heroes"]) == 5 and len(lineups["dire"]["heroes"]) == 5


def _lineup_side(players: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(players, key=lambda row: row["slot"])
    return {
        "players": ordered,
        "heroes": [row["hero_name"] for row in ordered],
        "hero_ids": [row["hero_id"] for row in ordered],
        "picks": [
            PlayerHeroPick(
                account_id=row["account_id"],
                player_name=row["player_name"],
                hero_id=row["hero_id"],
                hero_name=row["hero_name"],
                lane_role=row.get("lane_role", 0),
            )
            for row in ordered
        ],
    }


def _public_lineups(lineups: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        side: {
            "players": payload["players"],
            "heroes": payload["heroes"],
            "hero_ids": payload["hero_ids"],
        }
        for side, payload in lineups.items()
    }


def _player_name(player: dict[str, Any]) -> str:
    for key in ("name", "personaname", "player_name"):
        value = _optional_text(player.get(key))
        if value:
            return value
    account_id = _safe_int(player.get("account_id"), 0)
    return f"Игрок {account_id}" if account_id else "Игрок неизвестен"


def _team_id_from_lineup(players: list[dict[str, Any]]) -> int:
    counts: dict[int, int] = {}
    for player in players:
        team_id = _safe_int(player.get("team_id"), 0)
        if team_id > 0:
            counts[team_id] = counts.get(team_id, 0) + 1
    if not counts:
        return 0
    return max(counts.items(), key=lambda item: item[1])[0]


def _team_name_from_lineup(players: list[dict[str, Any]]) -> str | None:
    counts: dict[str, int] = {}
    for player in players:
        team_name = _optional_text(player.get("team_name"))
        if team_name:
            counts[team_name] = counts.get(team_name, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda item: item[1])[0]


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
        fallback_rows = _hero_rows_from_recent_team_details(
            [*picks_a, *picks_b],
            [*recent_a_details, *recent_b_details],
        )
        hero_rows = _player_hero_rows(client, [*picks_a, *picks_b], warnings)
        _merge_missing_hero_rows(hero_rows, fallback_rows)
        criteria.append(player_hero_comfort_criterion(picks_a, picks_b, hero_rows))
        criteria.append(lane_data_criterion(picks_a, picks_b))
        recent_a = _recent_roster_account_ids_from_details(recent_a_details)
        recent_b = _recent_roster_account_ids_from_details(recent_b_details)
        criteria.append(roster_stability_criterion(picks_a, picks_b, recent_a, recent_b))
    return criteria


def _player_hero_rows(
    client: OpenDotaClient,
    picks: list[PlayerHeroPick],
    warnings: list[str],
) -> dict[int, list[dict[str, Any]]]:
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
        lineups = _lineups_from_match_detail(detail)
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
        lineups = _lineups_from_match_detail(detail)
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


def _merge_missing_hero_rows(
    target: dict[int, list[dict[str, Any]]],
    fallback: dict[int, list[dict[str, Any]]],
) -> None:
    for account_id, fallback_rows in fallback.items():
        existing = target.setdefault(account_id, [])
        existing_hero_ids = {int(row.get("hero_id", 0) or 0) for row in existing}
        for row in fallback_rows:
            if int(row.get("hero_id", 0) or 0) not in existing_hero_ids:
                existing.append(row)


def _match_status(start_time: int, duration_seconds: int, now: int) -> str:
    if start_time > now:
        return "soon"
    if duration_seconds <= 0 and now - start_time < 10_800:
        return "live"
    if duration_seconds > 0 and start_time <= now <= start_time + duration_seconds + 900:
        return "live"
    return "recent"


def _int_param(params: dict[str, list[str]], key: str, default: int) -> int:
    values = params.get(key)
    if not values:
        return default
    return _safe_int(values[0], default)


def _required_int(payload: dict[str, Any], key: str) -> int:
    value = _safe_int(payload.get(key), 0)
    if value <= 0:
        raise ValueError(f"{key} is required.")
    return value


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any) -> float | None:
    text = str(value or "").strip().replace(",", ".")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _optional_text(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def main() -> None:
    server = OracleWebServer(("127.0.0.1", 0), OracleRequestHandler)
    host, port = server.server_address
    url = f"http://{host}:{port}/"
    if os.environ.get("ORACLE_DOTA_NO_BROWSER") != "1":
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    print(f"Oracle Dota is running at {url}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


APP_HTML = r"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Oracle Dota</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f3f5f7;
      --panel: #ffffff;
      --panel-soft: #f8fafc;
      --text: #141a22;
      --muted: #64748b;
      --line: #d8dee8;
      --line-soft: #e9edf3;
      --accent: #0f766e;
      --accent-dark: #115e59;
      --danger: #b42318;
      --warning: #a15c07;
      --blue: #1d4ed8;
      --good: #15803d;
      --shadow: 0 16px 38px rgba(15, 23, 42, .08);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    button, input, select, summary { font: inherit; }
    button {
      border: 0;
      border-radius: 7px;
      background: var(--accent);
      color: #fff;
      cursor: pointer;
      font-size: 14px;
      font-weight: 750;
      min-height: 38px;
      padding: 0 13px;
    }
    button.secondary { background: #e6ebf1; color: #1f2937; }
    button.ghost { background: transparent; color: var(--muted); border: 1px solid var(--line); }
    button:disabled { opacity: .6; cursor: wait; }
    input, select {
      width: 100%;
      min-height: 36px;
      border: 1px solid #cbd5e1;
      border-radius: 7px;
      background: #fff;
      color: var(--text);
      padding: 0 10px;
      font-size: 13px;
    }
    label {
      display: block;
      margin: 9px 0 5px;
      color: #344256;
      font-size: 12px;
      font-weight: 760;
    }
    h1, h2, h3, p { margin: 0; }
    .app {
      display: grid;
      grid-template-columns: minmax(340px, 410px) minmax(620px, 1fr);
      gap: 16px;
      min-height: 100vh;
      padding: 16px;
    }
    .sidebar, .workspace {
      display: grid;
      align-content: start;
      gap: 14px;
    }
    .topbar {
      grid-column: 1 / -1;
      display: flex;
      align-items: center;
      justify-content: space-between;
      min-height: 46px;
    }
    .brand { display: flex; align-items: baseline; gap: 10px; }
    .brand h1 { font-size: 25px; letter-spacing: 0; }
    .brand span { color: var(--muted); font-size: 13px; font-weight: 700; }
    .status { color: var(--muted); font-size: 13px; font-weight: 650; }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
      padding: 14px;
    }
    .panel.flat { box-shadow: none; }
    .panel-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 10px;
    }
    .panel-head h2, .panel-head h3 { font-size: 15px; letter-spacing: 0; }
    .muted { color: var(--muted); font-size: 13px; line-height: 1.35; }
    .actions {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 8px;
      align-items: center;
    }
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; }
    .match-list {
      display: grid;
      gap: 10px;
      max-height: 440px;
      overflow: auto;
      padding-right: 2px;
    }
    .match-group { display: grid; gap: 7px; }
    .group-title {
      margin-top: 2px;
      color: #475569;
      font-size: 11px;
      font-weight: 850;
      letter-spacing: .04em;
      text-transform: uppercase;
    }
    .match {
      width: 100%;
      height: auto;
      min-height: 82px;
      display: grid;
      gap: 7px;
      text-align: left;
      background: #fbfdff;
      color: var(--text);
      border: 1px solid var(--line-soft);
      padding: 10px;
    }
    .match:hover, .match.selected {
      border-color: var(--accent);
      background: #eef8f6;
    }
    .match-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .teams { font-size: 14px; font-weight: 830; line-height: 1.2; }
    .meta { color: var(--muted); font-size: 12px; font-weight: 600; line-height: 1.3; }
    .pill {
      display: inline-flex;
      align-items: center;
      min-height: 20px;
      border-radius: 999px;
      padding: 0 8px;
      background: #e8edf4;
      color: #334155;
      font-size: 10px;
      font-weight: 900;
      text-transform: uppercase;
      white-space: nowrap;
    }
    .pill.live { background: #fee2e2; color: var(--danger); }
    .pill.soon { background: #dcfce7; color: #166534; }
    .pill.draft { background: #dbeafe; color: var(--blue); }
    .score { color: #0f172a; font-size: 12px; font-weight: 850; }
    .forecast {
      padding: 18px;
      background: #fff;
    }
    .forecast-top {
      display: flex;
      align-items: start;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
    }
    .result {
      font-size: 30px;
      font-weight: 900;
      letter-spacing: 0;
      line-height: 1.08;
    }
    .confidence {
      display: inline-flex;
      align-items: center;
      min-height: 30px;
      padding: 0 10px;
      border-radius: 7px;
      background: #f1f5f9;
      color: #334155;
      font-size: 13px;
      font-weight: 800;
      white-space: nowrap;
    }
    .prob-board {
      display: grid;
      grid-template-columns: minmax(140px, 1fr) minmax(170px, 260px) minmax(140px, 1fr);
      gap: 12px;
      align-items: center;
    }
    .team-box {
      border: 1px solid var(--line-soft);
      border-radius: 8px;
      background: var(--panel-soft);
      padding: 12px;
      min-width: 0;
    }
    .team-label {
      color: var(--muted);
      font-size: 11px;
      font-weight: 850;
      letter-spacing: .03em;
      text-transform: uppercase;
    }
    .team-name {
      margin-top: 4px;
      font-size: 18px;
      font-weight: 900;
      line-height: 1.15;
      overflow-wrap: anywhere;
    }
    .team-percent {
      margin-top: 6px;
      font-size: 34px;
      font-weight: 950;
      line-height: 1;
    }
    .team-box.leader { border-color: rgba(15, 118, 110, .4); background: #eef8f6; }
    .split { display: grid; gap: 8px; }
    .split-bar {
      position: relative;
      height: 22px;
      border-radius: 999px;
      overflow: hidden;
      background: #e5e7eb;
      border: 1px solid #d1d5db;
    }
    .split-a, .factor-a {
      position: absolute;
      inset: 0 auto 0 0;
      width: 50%;
      background: var(--accent);
    }
    .split-b {
      position: absolute;
      inset: 0 0 0 auto;
      width: 50%;
      background: #a43d3d;
    }
    .split-label {
      display: flex;
      justify-content: space-between;
      color: var(--muted);
      font-size: 12px;
      font-weight: 750;
    }
    .chip-row {
      display: flex;
      flex-wrap: wrap;
      gap: 7px;
      margin-top: 14px;
    }
    .chip {
      display: inline-flex;
      align-items: center;
      min-height: 26px;
      border: 1px solid var(--line-soft);
      border-radius: 999px;
      background: #fff;
      color: #334155;
      padding: 0 9px;
      font-size: 12px;
      font-weight: 760;
    }
    .chip.ok { color: var(--good); border-color: #bbf7d0; background: #f0fdf4; }
    .chip.warn { color: var(--warning); border-color: #fed7aa; background: #fff7ed; }
    .tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 7px;
    }
    .tab {
      background: #eef2f7;
      color: #334155;
      border: 1px solid transparent;
      min-height: 32px;
      padding: 0 11px;
      font-size: 13px;
    }
    .tab.active {
      background: #e7f5f3;
      border-color: rgba(15, 118, 110, .28);
      color: var(--accent-dark);
    }
    .factor-list { display: grid; gap: 9px; }
    .factor-card {
      display: grid;
      grid-template-columns: minmax(180px, 1.1fr) minmax(210px, 1.5fr) minmax(110px, .7fr);
      gap: 12px;
      align-items: center;
      border: 1px solid var(--line-soft);
      border-radius: 8px;
      background: #fff;
      padding: 11px;
    }
    .factor-title { font-size: 13px; font-weight: 850; }
    .factor-sub { margin-top: 3px; color: var(--muted); font-size: 12px; line-height: 1.3; }
    .factor-meter {
      position: relative;
      height: 18px;
      border-radius: 999px;
      overflow: hidden;
      background: #e8edf3;
      border: 1px solid #d7dee8;
    }
    .factor-b {
      position: absolute;
      inset: 0 0 0 auto;
      background: #b45353;
    }
    .factor-numbers {
      display: flex;
      justify-content: space-between;
      margin-top: 6px;
      color: #475569;
      font-size: 12px;
      font-weight: 800;
    }
    .edge {
      text-align: right;
      font-size: 13px;
      font-weight: 850;
      overflow-wrap: anywhere;
    }
    .quality-list { display: grid; gap: 8px; }
    .quality-row {
      display: grid;
      grid-template-columns: minmax(150px, .7fr) 1fr;
      gap: 10px;
      border-top: 1px solid var(--line-soft);
      padding-top: 8px;
      font-size: 13px;
    }
    .quality-row:first-child { border-top: 0; padding-top: 0; }
    .quality-name { font-weight: 850; }
    .quality-text { color: #475569; line-height: 1.35; }
    .insights {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }
    .insight-box {
      border: 1px solid var(--line-soft);
      border-radius: 8px;
      background: var(--panel-soft);
      padding: 12px;
      min-height: 96px;
    }
    .insight-box h3 {
      margin-bottom: 8px;
      font-size: 13px;
    }
    .insight-box ul {
      margin: 0;
      padding-left: 18px;
      color: #475569;
      font-size: 13px;
      line-height: 1.45;
    }
    .lineups {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 9px;
    }
    .lineup {
      border: 1px solid var(--line-soft);
      border-radius: 8px;
      background: var(--panel-soft);
      padding: 10px;
      min-height: 126px;
    }
    .lineup-title {
      margin-bottom: 7px;
      font-size: 12px;
      font-weight: 900;
      color: #334155;
    }
    .lineup-row {
      display: grid;
      grid-template-columns: minmax(80px, 1fr) minmax(80px, 1fr);
      gap: 8px;
      padding: 5px 0;
      border-top: 1px solid #e5eaf0;
      font-size: 12px;
    }
    .lineup-row:first-of-type { border-top: 0; }
    details {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      padding: 0;
    }
    summary {
      cursor: pointer;
      padding: 12px 14px;
      font-size: 14px;
      font-weight: 850;
    }
    .details-body { padding: 0 14px 14px; }
    .empty {
      border: 1px dashed #cbd5e1;
      border-radius: 8px;
      color: var(--muted);
      padding: 14px;
      font-size: 13px;
      line-height: 1.35;
    }
    .summary-grid {
      display: grid;
      grid-template-columns: minmax(260px, 1.2fr) minmax(260px, .8fr);
      gap: 12px;
      margin-bottom: 14px;
    }
    .match-summary {
      display: grid;
      gap: 10px;
      border: 1px solid var(--line-soft);
      border-radius: 8px;
      background: var(--panel-soft);
      padding: 12px;
    }
    .match-title { font-size: 22px; font-weight: 930; line-height: 1.15; overflow-wrap: anywhere; }
    .summary-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 7px;
    }
    .metric-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
    }
    .metric-card {
      border: 1px solid var(--line-soft);
      border-radius: 8px;
      background: #fff;
      padding: 10px;
      min-height: 72px;
    }
    .metric-label {
      color: var(--muted);
      font-size: 11px;
      font-weight: 850;
      text-transform: uppercase;
      letter-spacing: .03em;
    }
    .metric-value {
      margin-top: 5px;
      font-size: 18px;
      font-weight: 920;
      line-height: 1.15;
      overflow-wrap: anywhere;
    }
    .notice {
      border: 1px solid #fed7aa;
      border-radius: 8px;
      background: #fff7ed;
      color: #7c2d12;
      padding: 10px 12px;
      font-size: 13px;
      line-height: 1.35;
    }
    .notice.critical {
      border-color: #fecaca;
      background: #fef2f2;
      color: #991b1b;
    }
    .section-note {
      color: var(--muted);
      font-size: 12px;
      line-height: 1.35;
      margin-bottom: 10px;
    }
    .export-box textarea {
      width: 100%;
      min-height: 190px;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px;
      resize: vertical;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
      line-height: 1.45;
      background: #0f172a;
      color: #e5edf7;
    }
    .compact .factor-sub,
    .compact .quality-text,
    .compact .section-note { font-size: 12px; }
    .compact .panel { padding: 11px; }
    .hide-technical .technical-block { display: none; }
    .hide-ai .ai-block { display: none; }
    .debug-json { display: none; }
    .debug .debug-json { display: block; }
    @media (max-width: 1040px) {
      .app { grid-template-columns: 1fr; }
      .prob-board { grid-template-columns: 1fr; }
      .factor-card { grid-template-columns: 1fr; }
      .summary-grid { grid-template-columns: 1fr; }
      .edge { text-align: left; }
    }
    @media (max-width: 680px) {
      .app { padding: 10px; }
      .topbar, .forecast-top, .panel-head { display: grid; align-items: start; }
      .insights, .lineups, .grid-2 { grid-template-columns: 1fr; }
      .quality-row { grid-template-columns: 1fr; }
      .team-percent { font-size: 28px; }
      .result { font-size: 24px; }
    }
  </style>
</head>
<body>
  <main class="app">
    <div class="topbar">
      <div class="brand">
        <h1>Oracle Dota</h1>
        <span>live-анализ матчей</span>
      </div>
      <div id="status" class="status">Загружаю матчи...</div>
    </div>

    <aside class="sidebar">
      <section class="panel">
        <div class="panel-head">
          <h2>Матчи</h2>
          <select id="matchLimit" style="max-width: 132px;">
            <option value="20">20 матчей</option>
            <option value="40" selected>40 матчей</option>
            <option value="80">80 матчей</option>
          </select>
        </div>
        <button id="refreshMatches" class="secondary" style="width: 100%; margin-bottom: 10px;">Обновить список</button>
        <div id="matches" class="match-list"></div>
      </section>

      <section class="panel flat">
        <div class="panel-head">
          <h2>База pro-матчей</h2>
          <button id="updateDatabase" class="ghost">Обновить</button>
        </div>
        <div id="databaseStatus" class="muted">Проверяю локальную базу...</div>
      </section>

      <section class="panel flat">
        <div class="panel-head">
          <h2>Драфт и игроки</h2>
          <button id="refreshDraft" class="ghost">Обновить</button>
        </div>
        <div id="draftStatus" class="muted" style="margin-bottom: 10px;">Нет выбранного матча.</div>
        <input id="matchId" placeholder="match_id" inputmode="numeric" style="margin-bottom: 10px;">
        <div class="lineups">
          <div class="lineup">
            <div class="lineup-title">Radiant</div>
            <div id="radiantLineup" class="muted">Нет данных.</div>
          </div>
          <div class="lineup">
            <div class="lineup-title">Dire</div>
            <div id="direLineup" class="muted">Нет данных.</div>
          </div>
        </div>
      </section>

      <details>
        <summary>Параметры расчёта</summary>
        <div class="details-body">
          <div class="grid-2">
            <div>
              <label>ID команды A</label>
              <input id="teamAId" inputmode="numeric">
            </div>
            <div>
              <label>ID команды B</label>
              <input id="teamBId" inputmode="numeric">
            </div>
          </div>
          <div class="grid-2">
            <div>
              <label>Название команды A</label>
              <input id="teamAName">
            </div>
            <div>
              <label>Название команды B</label>
              <input id="teamBName">
            </div>
          </div>
          <div class="grid-2">
            <div>
              <label>Сторона команды A</label>
              <select id="sideA">
                <option value="unknown">неизвестно</option>
                <option value="radiant">Radiant</option>
                <option value="dire">Dire</option>
              </select>
            </div>
            <div>
              <label>История карт</label>
              <input id="limit" value="50" inputmode="numeric">
            </div>
          </div>
          <label>Герои команды A</label>
          <input id="draftA" placeholder="Puck, Luna, Mars, Lion, Oracle">
          <label>Герои команды B</label>
          <input id="draftB" placeholder="Storm Spirit, Sven, Beastmaster, Rubick, Dazzle">
          <div class="grid-2">
            <div>
              <label>Коэффициент команды A</label>
              <input id="oddsA" placeholder="например 1.85" inputmode="decimal">
            </div>
            <div>
              <label>Коэффициент команды B</label>
              <input id="oddsB" placeholder="например 2.05" inputmode="decimal">
            </div>
          </div>
          <label>Файл статистики героев</label>
          <input id="heroStatsPath" placeholder="можно оставить пустым">
          <label>Файл весов модели</label>
          <input id="weightsPath" placeholder="configs/balanced.json или пусто">
          <div class="grid-2">
            <div>
              <label>Срок кэша, сек</label>
              <input id="cacheTtl" value="21600" inputmode="numeric">
            </div>
            <div>
              <label>Elo</label>
              <select id="useElo">
                <option value="true" selected>включён</option>
                <option value="false">выключен</option>
              </select>
            </div>
          </div>
        </div>
      </details>

      <details open>
        <summary>Настройки ИИ</summary>
        <div class="details-body">
          <div class="grid-2">
            <div>
              <label>Включить ИИ-анализ</label>
              <select id="aiEnabled">
                <option value="false" selected>выключен</option>
                <option value="true">включен</option>
              </select>
            </div>
            <div>
              <label>Провайдер</label>
              <select id="aiProvider">
                <option value="openai" selected>OpenAI</option>
                <option value="mock">mock-режим</option>
              </select>
            </div>
          </div>
          <label>API-ключ</label>
          <input id="aiApiKey" type="password" autocomplete="off" placeholder="sk-...">
          <div id="aiKeyMask" class="muted" style="margin-top: 5px;">Ключ не указан. Полный ключ не показывается после проверки.</div>
          <div class="grid-2">
            <div>
              <label>Режим анализа</label>
              <select id="aiMode">
                <option value="standard" selected>стандартный: gpt-5.5</option>
                <option value="premium">максимальный: gpt-5.5-pro</option>
              </select>
            </div>
            <div>
              <label>Reasoning effort</label>
              <select id="aiReasoning">
                <option value="low">low</option>
                <option value="medium">medium</option>
                <option value="high" selected>high</option>
                <option value="xhigh">xhigh</option>
              </select>
            </div>
          </div>
          <div class="grid-2">
            <div>
              <label>Модель</label>
              <input id="aiModel" value="gpt-5.5">
            </div>
            <div>
              <label>Таймаут, сек</label>
              <input id="aiTimeout" value="60" inputmode="numeric">
            </div>
          </div>
          <button id="checkAi" class="secondary" style="width: 100%; margin-top: 10px;">Проверить подключение</button>
          <div id="aiConnectionStatus" class="muted" style="margin-top: 8px;">ИИ отключен. Основной прогноз работает без него.</div>
        </div>
      </details>

      <details>
        <summary>Внешний контекст</summary>
        <div class="details-body">
          <label>Источник</label>
          <input id="contextSourceName" placeholder="например официальный Telegram команды">
          <label>Ссылка</label>
          <input id="contextSourceUrl" placeholder="https://...">
          <div class="grid-2">
            <div>
              <label>Дата публикации</label>
              <input id="contextPublishedAt" placeholder="YYYY-MM-DD HH:MM">
            </div>
            <div>
              <label>Команда</label>
              <input id="contextTeam" placeholder="Team A / Team B">
            </div>
          </div>
          <div class="grid-2">
            <div>
              <label>Тип</label>
              <select id="contextType">
                <option value="roster">roster</option>
                <option value="standin">standin</option>
                <option value="schedule">schedule</option>
                <option value="motivation">motivation</option>
                <option value="patch">patch</option>
                <option value="tournament">tournament</option>
                <option value="other" selected>other</option>
              </select>
            </div>
            <div>
              <label>Confidence</label>
              <input id="contextConfidence" value="0.70" inputmode="decimal">
            </div>
          </div>
          <label>Краткое описание</label>
          <input id="contextSummary" placeholder="только подтвержденный факт из источника">
          <button id="addContext" class="secondary" style="width: 100%; margin-top: 10px;">Добавить контекст</button>
          <div id="externalContextList" class="muted" style="margin-top: 8px;">Подтвержденный внешний контекст не найден.</div>
        </div>
      </details>

      <details>
        <summary>Отображение и экспорт</summary>
        <div class="details-body">
          <div class="grid-2">
            <div>
              <label>Плотность</label>
              <select id="viewDensity">
                <option value="normal" selected>обычный режим</option>
                <option value="compact">компактный режим</option>
              </select>
            </div>
            <div>
              <label>Технические блоки</label>
              <select id="showTechnical">
                <option value="false" selected>свернуть</option>
                <option value="true">показать</option>
              </select>
            </div>
          </div>
          <div class="grid-2">
            <div>
              <label>AI-анализ</label>
              <select id="showAi">
                <option value="true" selected>показать</option>
                <option value="false">скрыть</option>
              </select>
            </div>
            <div>
              <label>Debug JSON</label>
              <select id="debugJson">
                <option value="false" selected>скрыть</option>
                <option value="true">показать</option>
              </select>
            </div>
          </div>
          <div class="grid-2" style="margin-top: 10px;">
            <button id="exportMarkdown" class="secondary">Экспорт Markdown</button>
            <button id="exportJson" class="secondary">Экспорт JSON</button>
          </div>
        </div>
      </details>
    </aside>

    <section class="workspace">
      <section class="panel forecast">
        <div class="summary-grid">
          <div class="match-summary">
            <div class="metric-label">Prediction Summary</div>
            <div id="matchTitle" class="match-title">Матч не выбран</div>
            <div class="summary-meta">
              <span id="modeBadge" class="chip warn">режим: ожидание</span>
              <span id="dataBadge" class="chip warn">данные: ожидание</span>
              <span id="aiBadge" class="chip warn">ИИ: отключен</span>
              <span id="calibrationBadge" class="chip warn">калибровка: heuristic</span>
            </div>
            <div id="matchMetaSummary" class="muted">Выбери live/ближайший матч слева или введи команды вручную.</div>
          </div>
          <div class="metric-grid">
            <div class="metric-card">
              <div class="metric-label">Турнир</div>
              <div id="leagueValue" class="metric-value">нет данных</div>
            </div>
            <div class="metric-card">
              <div class="metric-label">Дата и время</div>
              <div id="timeValue" class="metric-value">нет данных</div>
            </div>
            <div class="metric-card">
              <div class="metric-label">Формат серии</div>
              <div id="seriesValue" class="metric-value">нет данных</div>
            </div>
            <div class="metric-card">
              <div class="metric-label">Патч</div>
              <div id="patchValue" class="metric-value">не указан</div>
            </div>
          </div>
        </div>
        <div class="forecast-top">
          <div>
            <h2>Win Probability</h2>
            <div id="summary" class="result" style="margin-top: 8px;">Матч не выбран</div>
          </div>
          <div id="confidence" class="confidence">Ожидание данных</div>
        </div>

        <div class="prob-board">
          <div id="teamABox" class="team-box">
            <div class="team-label">Команда A</div>
            <div id="teamAResultName" class="team-name">-</div>
            <div id="teamAResultPct" class="team-percent">50.0%</div>
          </div>
          <div class="split">
            <div class="split-bar">
              <div id="splitA" class="split-a"></div>
              <div id="splitB" class="split-b"></div>
            </div>
            <div class="split-label">
              <span id="splitALabel">A 50.0%</span>
              <span id="splitBLabel">B 50.0%</span>
            </div>
          </div>
          <div id="teamBBox" class="team-box">
            <div class="team-label">Команда B</div>
            <div id="teamBResultName" class="team-name">-</div>
            <div id="teamBResultPct" class="team-percent">50.0%</div>
          </div>
        </div>
        <div id="dataChips" class="chip-row">
          <span class="chip warn">Ожидается расчёт</span>
        </div>
        <div id="probabilityNotice" class="notice" style="margin-top: 12px;">Вероятность модели, не гарантия результата.</div>
        <div class="actions" style="grid-template-columns: 1fr auto; margin-top: 16px;">
          <button id="predict">Сделать прогноз</button>
          <button id="clear" class="secondary">Очистить</button>
        </div>
      </section>

      <section class="panel">
        <div class="panel-head">
          <h2>Pre-draft vs Post-draft</h2>
        </div>
        <div id="draftDelta" class="quality-list">
          <div class="empty">Драфт еще не доступен. Показывается только pre-draft прогноз.</div>
        </div>
      </section>

      <section class="panel">
        <div class="panel-head">
          <h2>Факторы прогноза</h2>
          <div class="tabs">
            <button class="tab active" data-tab="all">Все</button>
            <button class="tab" data-tab="team">Команды</button>
            <button class="tab" data-tab="draft">Драфт</button>
            <button class="tab" data-tab="player">Игроки</button>
          </div>
        </div>
        <div id="criteria" class="factor-list">
          <div class="empty">После расчёта здесь появятся ключевые преимущества по каждому фактору.</div>
        </div>
      </section>

      <section class="panel technical-block">
        <div class="panel-head">
          <h2>Качество данных</h2>
        </div>
        <div id="dataQuality" class="quality-list">
          <div class="empty">Статус источников появится после прогноза.</div>
        </div>
      </section>

      <section class="panel">
        <div class="panel-head">
          <h2>Драфтовый разбор</h2>
        </div>
        <div id="draftBreakdown" class="quality-list">
          <div class="empty">После расчёта здесь появятся линии, синергия, контрпики, комфорт и win conditions.</div>
        </div>
      </section>

      <section class="panel ai-block">
        <div class="panel-head">
          <h2>AI-анализ</h2>
        </div>
        <div class="section-note">ИИ объясняет и проверяет прогноз, но не назначает вероятность победы.</div>
        <div id="aiAnalysis" class="quality-list">
          <div class="empty">После прогноза здесь появится объяснение, проверка данных, внешний контекст и критика прогноза.</div>
        </div>
      </section>

      <section class="panel">
        <div class="panel-head">
          <h2>External Context</h2>
        </div>
        <div id="externalContextPanel" class="quality-list">
          <div class="empty">Подтвержденный внешний контекст не найден.</div>
        </div>
      </section>

      <section class="panel">
        <div class="panel-head">
          <h2>Пояснения</h2>
        </div>
        <div class="insights">
          <div class="insight-box">
            <h3>Почему выше</h3>
            <ul id="whyList"><li>Нет рассчитанного прогноза.</li></ul>
          </div>
          <div class="insight-box">
            <h3>Риски прогноза</h3>
            <ul id="riskList"><li>Нет рассчитанного прогноза.</li></ul>
          </div>
        </div>
      </section>

      <section class="panel export-box">
        <div class="panel-head">
          <h2>Экспорт отчета</h2>
        </div>
        <div class="section-note">Экспорт не включает API-ключ и подходит для сохранения snapshot прогноза перед матчем.</div>
        <textarea id="exportOutput" readonly placeholder="Нажми экспорт Markdown или JSON после расчета прогноза."></textarea>
      </section>

      <section class="panel debug-json">
        <div class="panel-head">
          <h2>Raw JSON</h2>
        </div>
        <pre id="rawJson" class="empty">Debug JSON скрыт по умолчанию.</pre>
      </section>
    </section>
  </main>

  <script>
    const $ = (id) => document.getElementById(id);
    const INFORMATIONAL_CRITERIA = new Set(["experience", "draft_completeness", "lane_data"]);
    const CATEGORY_BY_KEY = {
      team_strength: "team",
      recent_form: "team",
      momentum: "team",
      side: "team",
      closing_speed: "team",
      head_to_head: "team",
      market_odds: "team",
      draft_teamfight: "draft",
      draft_control: "draft",
      draft_tempo: "draft",
      draft_scaling: "draft",
      draft_objectives: "draft",
      draft_save_sustain: "draft",
      draft_high_ground: "draft",
      draft_counters: "draft",
      hero_stats_winrate: "draft",
      hero_stats_pairs: "draft",
      hero_stats_matchups: "draft",
      player_hero_comfort: "player",
      roster_stability: "player"
    };
    let selectedMatchId = null;
    let selectedLineups = null;
    let selectedMatchMeta = null;
    let activeTab = "all";
    let lastPrediction = null;
    let externalContexts = [];

    function setStatus(text) { $("status").textContent = text; }
    function pct(value) { return `${(value * 100).toFixed(1)}%`; }
    function pct100(value) { return `${Number(value || 0).toFixed(1)}%`; }
    function when(ts) {
      if (!ts) return "время неизвестно";
      return new Date(ts * 1000).toLocaleString("ru-RU", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
    }
    function statusLabel(status) {
      if (status === "live") return "live";
      if (status === "soon") return "скоро";
      return "недавний";
    }
    function groupLabel(status) {
      if (status === "live") return "Идут сейчас";
      if (status === "soon") return "Скоро";
      return "Недавние";
    }

    async function loadMatches() {
      setStatus("Загружаю матчи...");
      $("matches").innerHTML = `<div class="empty">Загрузка...</div>`;
      try {
        const response = await fetch(`/api/matches?limit=${encodeURIComponent($("matchLimit").value)}`);
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Не удалось загрузить матчи");
        renderMatches(data.matches || []);
        setStatus("Матчи загружены");
      } catch (error) {
        $("matches").innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
        setStatus("Ошибка загрузки матчей");
      }
    }

    async function loadDatabaseStatus() {
      try {
        const response = await fetch("/api/database-status");
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Не удалось получить статус базы");
        renderDatabaseStatus(data);
      } catch (error) {
        $("databaseStatus").textContent = `Ошибка статуса базы: ${error.message}`;
      }
    }

    async function updateDatabase() {
      $("databaseStatus").textContent = "Обновляю базу pro-матчей...";
      try {
        const response = await fetch("/api/update-database", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Не удалось обновить базу");
        renderDatabaseStatus(data.status || data);
      } catch (error) {
        $("databaseStatus").textContent = `Обновление не выполнено: ${error.message}`;
      }
    }

    function renderDatabaseStatus(data) {
      const warnings = (data.warnings || []).join(" ");
      const connected = (data.connected_sources || []).join(", ") || "нет";
      const missing = (data.not_configured_sources || []).join(", ") || "нет";
      $("databaseStatus").innerHTML = `
        <div>Всего: <strong>${data.total_matches || 0}</strong> · пригодно: <strong>${data.eligible_for_training || 0}</strong> · исключено: <strong>${data.excluded_from_training || 0}</strong></div>
        <div>Цель: минимум ${data.target_min_matches || 10000}, оптимум ${data.target_ideal_matches || 25000}+</div>
        <div>Подключены: ${escapeHtml(connected)}</div>
        <div>Не настроены: ${escapeHtml(missing)}</div>
        <div>${escapeHtml(warnings || "База ожидает загрузки источников.")}</div>
      `;
    }

    function renderMatches(matches) {
      if (!matches.length) {
        $("matches").innerHTML = `<div class="empty">Матчи не найдены.</div>`;
        return;
      }
      const groups = { live: [], soon: [], recent: [] };
      for (const match of matches) {
        const key = groups[match.status] ? match.status : "recent";
        groups[key].push(match);
      }
      $("matches").innerHTML = "";
      for (const key of ["live", "soon", "recent"]) {
        if (!groups[key].length) continue;
        const group = document.createElement("div");
        group.className = "match-group";
        group.innerHTML = `<div class="group-title">${groupLabel(key)}</div>`;
        for (const match of groups[key]) {
          group.appendChild(matchButton(match));
        }
        $("matches").appendChild(group);
      }
    }

    function matchButton(match) {
      const button = document.createElement("button");
      button.className = "match";
      const hasDraft = match.lineups?.radiant?.heroes?.length === 5 && match.lineups?.dire?.heroes?.length === 5;
      const score = match.status === "live" && Number.isFinite(match.radiant_score) && Number.isFinite(match.dire_score)
        ? `${match.radiant_score}:${match.dire_score}`
        : "";
      button.innerHTML = `
        <div class="match-top">
          <span class="pill ${match.status}">${statusLabel(match.status)}</span>
          <span class="score">${escapeHtml(score)}</span>
        </div>
        <div class="teams">${escapeHtml(match.radiant_name)} vs ${escapeHtml(match.dire_name)}</div>
        <div class="meta">${escapeHtml(matchMeta(match))}</div>
        <div>${hasDraft ? '<span class="pill draft">драфт есть</span>' : ''}</div>
      `;
      button.addEventListener("click", () => selectMatch(match, button));
      return button;
    }

    function matchMeta(match) {
      const pieces = [when(match.start_time), `match ${match.match_id}`];
      if (match.status === "live") pieces.push(formatDuration(match.duration_seconds));
      if (match.source) pieces.push(match.source);
      return pieces.join(" · ");
    }

    function formatDuration(seconds) {
      const value = Math.max(0, Number(seconds) || 0);
      const minutes = Math.floor(value / 60);
      const rest = value % 60;
      return `${minutes}:${String(rest).padStart(2, "0")}`;
    }

    function selectMatch(match, element) {
      selectedMatchId = match.match_id;
      selectedLineups = match.lineups || null;
      selectedMatchMeta = match;
      document.querySelectorAll(".match").forEach((node) => node.classList.remove("selected"));
      element.classList.add("selected");
      $("teamAId").value = match.radiant_team_id;
      $("teamBId").value = match.dire_team_id;
      $("teamAName").value = match.radiant_name;
      $("teamBName").value = match.dire_name;
      $("sideA").value = "radiant";
      $("matchId").value = match.match_id;
      $("draftA").value = "";
      $("draftB").value = "";
      setForecastTeams(match.radiant_name, match.dire_name, 0, 0);
      $("summary").textContent = `${match.radiant_name} vs ${match.dire_name}`;
      $("matchTitle").textContent = `${match.radiant_name} vs ${match.dire_name}`;
      $("matchMetaSummary").textContent = matchMeta(match);
      $("leagueValue").textContent = match.league_id ? `League ${match.league_id}` : "нет данных";
      $("timeValue").textContent = when(match.start_time);
      $("seriesValue").textContent = match.series_id ? `series ${match.series_id}` : "нет данных";
      $("patchValue").textContent = "не указан";
      $("confidence").textContent = "Матч выбран";
      setStatus(`Выбран матч ${match.match_id}`);
      if (selectedLineups) {
        applyLineups(selectedLineups, "Драфт и игроки загружены из live-ленты.");
      } else {
        loadDraft(match.match_id);
      }
    }

    async function loadDraft(matchId = selectedMatchId) {
      if (!matchId) {
        $("draftStatus").textContent = "Нет выбранного матча.";
        return;
      }
      $("draftStatus").textContent = "Загружаю драфт и игроков...";
      renderLineup("radiantLineup", []);
      renderLineup("direLineup", []);
      try {
        const response = await fetch(`/api/match-detail?match_id=${encodeURIComponent(matchId)}`);
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Не удалось загрузить драфт");
        selectedLineups = data.lineups || null;
        applyLineups(data.lineups, data.message);
      } catch (error) {
        $("draftStatus").textContent = error.message;
        renderLineup("radiantLineup", []);
        renderLineup("direLineup", []);
      }
    }

    function applyLineups(lineups, message) {
      const radiant = lineups?.radiant || { players: [], heroes: [] };
      const dire = lineups?.dire || { players: [], heroes: [] };
      renderLineup("radiantLineup", radiant.players);
      renderLineup("direLineup", dire.players);
      if (radiant.heroes.length === 5) $("draftA").value = radiant.heroes.join(", ");
      if (dire.heroes.length === 5) $("draftB").value = dire.heroes.join(", ");
      $("draftStatus").textContent = message;
    }

    function renderLineup(containerId, players) {
      const container = $(containerId);
      if (!players || !players.length) {
        container.className = "muted";
        container.textContent = "Нет данных.";
        return;
      }
      container.className = "";
      container.innerHTML = players.map((player) => `
        <div class="lineup-row">
          <div>${escapeHtml(player.player_name)}</div>
          <div>${escapeHtml(player.hero_name)}</div>
        </div>
      `).join("");
    }

    function escapeHtml(value) {
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }

    async function predict() {
      $("predict").disabled = true;
      setStatus("Считаю прогноз...");
      $("summary").textContent = "Считаю прогноз...";
      $("criteria").innerHTML = `<div class="empty">Загружаю историю команд и критерии.</div>`;
      $("dataQuality").innerHTML = `<div class="empty">Проверяю источники данных.</div>`;
      $("draftBreakdown").innerHTML = `<div class="empty">Собираю драфтовый разбор.</div>`;
      $("draftDelta").innerHTML = `<div class="empty">Сравниваю pre-draft и post-draft.</div>`;
      $("aiAnalysis").innerHTML = `<div class="empty">Готовлю AI-аудит и критику прогноза.</div>`;
      const payload = {
        team_a_id: $("teamAId").value,
        team_b_id: $("teamBId").value,
        team_a_name: $("teamAName").value,
        team_b_name: $("teamBName").value,
        side_a: $("sideA").value,
        limit: $("limit").value,
        draft_a: $("draftA").value,
        draft_b: $("draftB").value,
        match_id: $("matchId").value,
        hero_stats_path: $("heroStatsPath").value,
        weights_path: $("weightsPath").value,
        odds_a: $("oddsA").value,
        odds_b: $("oddsB").value,
        cache_ttl: $("cacheTtl").value,
        lineups: selectedLineups,
        target_start_time: selectedMatchMeta?.start_time || "",
        prediction_timestamp: Math.floor(Date.now() / 1000),
        league_id: selectedMatchMeta?.league_id || "",
        series_type: selectedMatchMeta?.series_id ? `series ${selectedMatchMeta.series_id}` : "",
        radiant_team_id: selectedMatchMeta?.radiant_team_id || "",
        dire_team_id: selectedMatchMeta?.dire_team_id || "",
        match_status: selectedMatchMeta?.status || "",
        use_elo: $("useElo").value === "true",
        ai_settings: aiSettings(),
        external_context: externalContexts
      };
      try {
        const response = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Не удалось посчитать прогноз");
        lastPrediction = data.prediction;
        renderPrediction(data.prediction);
        setStatus("Прогноз готов");
      } catch (error) {
        $("summary").textContent = "Ошибка прогноза";
        $("criteria").innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
        $("dataQuality").innerHTML = `<div class="empty">Расчёт не завершён.</div>`;
        $("draftBreakdown").innerHTML = `<div class="empty">Драфтовый разбор не построен.</div>`;
        $("draftDelta").innerHTML = `<div class="empty">Pre/Post сравнение не построено.</div>`;
        $("aiAnalysis").innerHTML = `<div class="empty">AI-анализ не построен.</div>`;
        $("whyList").innerHTML = `<li>Нет результата.</li>`;
        $("riskList").innerHTML = `<li>${escapeHtml(error.message)}</li>`;
        setStatus("Ошибка");
      } finally {
        $("predict").disabled = false;
      }
    }

    function renderPrediction(prediction) {
      const a = prediction.team_a_probability;
      const b = prediction.team_b_probability;
      const leader = a >= b ? prediction.team_a : prediction.team_b;
      $("summary").textContent = `${leader}: ${pct(Math.max(a, b))}`;
      $("confidence").textContent = `Уверенность: ${prediction.confidence}`;
      setForecastTeams(prediction.team_a, prediction.team_b, a, b);
      renderDataChips(prediction);
      renderFactors(prediction);
      renderSummary(prediction);
      renderDraftDelta(prediction);
      renderQuality(prediction);
      renderDraftBreakdown(prediction);
      renderAIAnalysis(prediction);
      renderExternalContext(prediction.external_context || externalContexts);
      renderInsights(prediction);
      $("rawJson").textContent = JSON.stringify(prediction, null, 2);
    }

    function setForecastTeams(nameA, nameB, probA, probB) {
      $("teamAResultName").textContent = nameA || "-";
      $("teamBResultName").textContent = nameB || "-";
      $("teamAResultPct").textContent = pct(probA || 0);
      $("teamBResultPct").textContent = pct(probB || 0);
      $("splitA").style.width = `${Math.max(0, Math.min(100, (probA || 0) * 100))}%`;
      $("splitB").style.width = `${Math.max(0, Math.min(100, (probB || 0) * 100))}%`;
      $("splitALabel").textContent = `${nameA || "A"} ${pct(probA || 0)}`;
      $("splitBLabel").textContent = `${nameB || "B"} ${pct(probB || 0)}`;
      $("teamABox").classList.toggle("leader", (probA || 0) >= (probB || 0) && (probA || 0) > 0);
      $("teamBBox").classList.toggle("leader", (probB || 0) > (probA || 0));
    }

    function renderSummary(prediction) {
      const leader = prediction.team_a_probability >= prediction.team_b_probability ? prediction.team_a : prediction.team_b;
      const diff = Math.abs(prediction.team_a_probability - prediction.team_b_probability);
      const q = prediction.data_quality || {};
      const aiStatus = prediction.ai_analysis?.ai_status || {};
      const ml = prediction.ml_result || {};
      $("matchTitle").textContent = `${prediction.team_a} vs ${prediction.team_b}`;
      $("modeBadge").className = "chip ok";
      $("modeBadge").textContent = `режим: ${modeLabel(prediction.prediction_mode)}`;
      $("dataBadge").className = `chip ${qualityClass(q.score)}`;
      $("dataBadge").textContent = `данные: ${qualityLevel(q.score)} ${q.score ?? "n/a"}/100`;
      $("aiBadge").className = `chip ${aiStatus.connected ? "ok" : "warn"}`;
      $("aiBadge").textContent = `ИИ: ${aiStatus.connected ? "подключен" : aiStatus.status === "mock" ? "mock/отключен" : "отключен"}`;
      $("calibrationBadge").className = `chip ${ml.used_ml ? "ok" : "warn"}`;
      $("calibrationBadge").textContent = ml.used_ml ? `калибровка: ${ml.calibration_status}` : "калибровка: heuristic";
      $("matchMetaSummary").textContent = `Фаворит: ${leader}. Разница вероятностей: ${(diff * 100).toFixed(1)} п.п. Вероятность модели, не гарантия результата.`;
      $("leagueValue").textContent = selectedMatchMeta?.league_id ? `League ${selectedMatchMeta.league_id}` : "нет данных";
      $("timeValue").textContent = selectedMatchMeta?.start_time ? when(selectedMatchMeta.start_time) : "нет данных";
      $("seriesValue").textContent = selectedMatchMeta?.series_id ? `series ${selectedMatchMeta.series_id}` : "нет данных";
      $("patchValue").textContent = q.patch || "не указан";
      $("probabilityNotice").className = q.score < 35 ? "notice critical" : "notice";
      $("probabilityNotice").textContent = q.score < 35
        ? "Прогноз построен на слабых данных. Использовать с осторожностью. Вероятность модели, не гарантия результата."
        : "Вероятность модели, не гарантия результата.";
    }

    function renderDraftDelta(prediction) {
      const draft = prediction.draft_breakdown;
      if (!draft) {
        const mode = prediction.prediction_mode === "draft_in_progress"
          ? "Драфт не завершен, оценка предварительная."
          : "Драфт еще не доступен. Показывается только pre-draft прогноз.";
        $("draftDelta").innerHTML = `<div class="empty">${escapeHtml(mode)}</div>`;
        return;
      }
      const delta = Number(draft.draft_probability_delta || 0);
      const beneficiary = Math.abs(delta) < 0.005 ? "никто явно" : (delta > 0 ? prediction.team_a : prediction.team_b);
      const rows = [
        ["До драфта", `${prediction.team_a} ${pct(draft.pre_draft_probability || prediction.model_probability || prediction.team_a_probability)}`],
        ["После драфта", `${prediction.team_a} ${pct(draft.post_draft_probability || prediction.team_a_probability)}`],
        ["Изменение", `${(delta * 100).toFixed(1)} п.п.`],
        ["Кто выиграл от драфта", beneficiary],
        ["Причины", (draft.main_reasons_for_delta || []).join("; ") || "нет явного изменения"]
      ];
      $("draftDelta").innerHTML = rows.map(([name, value]) => `
        <div class="quality-row">
          <div class="quality-name">${escapeHtml(name)}</div>
          <div class="quality-text">${escapeHtml(value)}</div>
        </div>
      `).join("");
    }

    function renderExternalContext(items) {
      const rows = Array.isArray(items) ? items : [];
      if (!rows.length) {
        $("externalContextPanel").innerHTML = `<div class="empty">Подтвержденный внешний контекст не найден.</div>`;
        return;
      }
      $("externalContextPanel").innerHTML = rows.map((item) => `
        <div class="quality-row">
          <div class="quality-name">${escapeHtml(item.context_type || "other")} · ${escapeHtml(item.team || "матч")}</div>
          <div class="quality-text">
            ${escapeHtml(item.summary || "")}<br>
            Источник: <a href="${escapeHtml(item.source_url || "#")}" target="_blank" rel="noreferrer">${escapeHtml(item.source_name || "source")}</a>
            · confidence ${escapeHtml(item.confidence ?? "n/a")}
          </div>
        </div>
      `).join("");
    }

    function renderDataChips(prediction) {
      const info = prediction.criteria.filter(isInformational);
      const chips = info.slice(0, 4).map((criterion) => {
        const status = criterionShortStatus(criterion);
        const cls = status === "успешно" ? "ok" : "warn";
        return `<span class="chip ${cls}">${escapeHtml(criterion.label)}: ${status}</span>`;
      });
      if (prediction.prediction_mode) {
        chips.unshift(`<span class="chip ok">Режим: ${modeLabel(prediction.prediction_mode)}</span>`);
      }
      if (prediction.data_quality) {
        const cls = prediction.data_quality.score >= 70 ? "ok" : "warn";
        chips.unshift(`<span class="chip ${cls}">Качество данных: ${prediction.data_quality.score}/100</span>`);
      }
      if (!prediction.criteria.some((criterion) => criterion.key === "market_odds" && criterion.available)) {
        chips.push(`<span class="chip warn">Коэффициенты: не введены</span>`);
      }
      if (prediction.leakage_report) {
        const cls = prediction.leakage_report.leakage_check_passed ? "ok" : "warn";
        chips.push(`<span class="chip ${cls}">Утечка: ${prediction.leakage_report.leakage_check_passed ? "проверено" : "неполно"}</span>`);
      }
      $("dataChips").innerHTML = chips.length ? chips.join("") : `<span class="chip ok">Данные получены</span>`;
    }

    function renderFactors(prediction) {
      const rows = prediction.criteria
        .filter((criterion) => !isInformational(criterion))
        .filter((criterion) => activeTab === "all" || categoryOf(criterion) === activeTab)
        .sort((x, y) => Math.abs(y.contribution) - Math.abs(x.contribution));
      if (!rows.length) {
        $("criteria").innerHTML = `<div class="empty">В этой группе пока нет факторов.</div>`;
        return;
      }
      $("criteria").innerHTML = rows.map((criterion) => factorCard(criterion, prediction)).join("");
    }

    function factorCard(criterion, prediction) {
      const normalized = normalizedPercents(criterion);
      const edge = !criterion.available || Math.abs(criterion.advantage) < 0.03
        ? "нейтрально"
        : (criterion.advantage > 0 ? prediction.team_a : prediction.team_b);
      const status = criterion.available ? "" : "мало данных";
      return `
        <div class="factor-card">
          <div>
            <div class="factor-title">${escapeHtml(criterion.label)}</div>
            <div class="factor-sub">${escapeHtml(status || criterion.explanation || "")}</div>
          </div>
          <div>
            <div class="factor-meter">
              <div class="factor-a" style="width: ${normalized.a.toFixed(2)}%;"></div>
              <div class="factor-b" style="width: ${normalized.b.toFixed(2)}%;"></div>
            </div>
            <div class="factor-numbers">
              <span>${escapeHtml(prediction.team_a)} ${pct100(normalized.a)}</span>
              <span>${escapeHtml(prediction.team_b)} ${pct100(normalized.b)}</span>
            </div>
          </div>
          <div class="edge">${escapeHtml(edge)}</div>
        </div>
      `;
    }

    function renderQuality(prediction) {
      const rows = prediction.criteria.filter(isInformational);
      const qualityRows = [];
      if (prediction.data_quality) {
        const q = prediction.data_quality;
        qualityRows.push(`
          <div class="quality-row">
            <div class="quality-name">Data Quality Score</div>
            <div class="quality-text">${q.score}/100 · ${escapeHtml(q.level)} · Team A карт: ${q.team_a_matches_used ?? "?"} · Team B карт: ${q.team_b_matches_used ?? "?"}</div>
          </div>
          <div class="quality-row">
            <div class="quality-name">Статус данных</div>
            <div class="quality-text">target_start_time: ${q.target_start_time_known ? "есть" : "нет"} · патч: ${q.patch || "не указан"} · составы: ${q.lineups_known ? "известны" : "нет данных"} · драфт: ${q.draft_complete ? "полный" : q.draft_available ? "неполный" : "нет"}</div>
          </div>
          <div class="quality-row">
            <div class="quality-name">Critical</div>
            <div class="quality-text">${escapeHtml((q.blocking_issues || []).join("; ") || "нет")}</div>
          </div>
          <div class="quality-row">
            <div class="quality-name">Warning</div>
            <div class="quality-text">${escapeHtml((q.warnings || []).join("; ") || "нет")}</div>
          </div>
          <div class="quality-row">
            <div class="quality-name">Missing data</div>
            <div class="quality-text">${escapeHtml((q.missing_data || []).join("; ") || "нет")}</div>
          </div>
          <div class="quality-row">
            <div class="quality-name">Recommendations</div>
            <div class="quality-text">${escapeHtml((q.recommendations || []).join("; ") || "нет")}</div>
          </div>
        `);
      }
      if (prediction.leakage_report) {
        const leak = prediction.leakage_report;
        qualityRows.push(`
          <div class="quality-row">
            <div class="quality-name">Проверка утечки</div>
            <div class="quality-text">${leak.leakage_check_passed ? "пройдена" : "неполная"} · target исключён: ${leak.excluded_target_match ? "да" : "нет"} · будущих карт исключено: ${leak.excluded_future_matches_count}</div>
          </div>
        `);
      }
      for (const warning of prediction.technical_warnings || []) {
        qualityRows.push(`
          <div class="quality-row">
            <div class="quality-name">Техническое предупреждение</div>
            <div class="quality-text">${escapeHtml(warning)}</div>
          </div>
        `);
      }
      const infoRows = rows.map((criterion) => `
        <div class="quality-row">
          <div class="quality-name">${escapeHtml(criterion.label)}</div>
          <div class="quality-text">${escapeHtml(criterionStatus(criterion))}</div>
        </div>
      `);
      $("dataQuality").innerHTML = [...qualityRows, ...infoRows].join("") || `<div class="empty">Нет отдельных информационных статусов.</div>`;
    }

    function renderDraftBreakdown(prediction) {
      const draft = prediction.draft_breakdown;
      if (!draft) {
        $("draftBreakdown").innerHTML = `<div class="empty">Драфт отсутствует или текущий режим не использует драфтовые факторы.</div>`;
        return;
      }
      const rows = [
        ["Прогноз до пиков", pct(draft.pre_draft_probability || 0)],
        ["Прогноз после пиков", pct(draft.post_draft_probability || 0)],
        ["Изменение после драфта", `${((draft.draft_probability_delta || 0) * 100).toFixed(1)} п.п.`],
        ["Draft confidence", pct(draft.draft_confidence || 0)],
        ["Линии", laneSummary(draft.lane_breakdown)],
        ["Синергия", deltaSummary(draft.synergy_breakdown?.synergy_delta)],
        ["Контрпики", deltaSummary(draft.counter_breakdown?.counter_delta)],
        ["Комфорт игроков", deltaSummary(draft.comfort_breakdown?.player_delta)],
        ["Комфорт команды", deltaSummary(draft.comfort_breakdown?.team_delta)],
        ["Win condition Team A", draft.win_conditions?.team_a_win_condition || "нет данных"],
        ["Win condition Team B", draft.win_conditions?.team_b_win_condition || "нет данных"],
        ["Причины изменения", (draft.main_reasons_for_delta || []).join("; ")],
        ["Предупреждения", (draft.draft_warnings || []).slice(0, 5).join("; ") || "нет критичных предупреждений"]
      ];
      $("draftBreakdown").innerHTML = rows.map(([name, value]) => `
        <div class="quality-row">
          <div class="quality-name">${escapeHtml(name)}</div>
          <div class="quality-text">${escapeHtml(value)}</div>
        </div>
      `).join("");
    }

    function renderAIAnalysis(prediction) {
      const ai = prediction.ai_analysis;
      if (!ai) {
        $("aiAnalysis").innerHTML = `<div class="empty">AI-блок отключен или не построен. Основной прогноз работает без него.</div>`;
        return;
      }
      const risks = ai.forecast_risks || {};
      const audit = ai.data_audit || {};
      const draft = ai.draft_analysis || {};
      const status = ai.enabled ? `${ai.provider} · ${ai.model}` : "ИИ-анализ отключен. Укажите API-ключ в настройках или .env";
      $("aiAnalysis").innerHTML = `
        <div class="quality-row">
          <div class="quality-name">Статус AI</div>
          <div class="quality-text">${escapeHtml(status)}</div>
        </div>
        <details open>
          <summary>AI Report</summary>
          <div class="details-body">${escapeHtml(ai.final_human_report || ai.summary || "нет текста")}<br>${escapeHtml(ai.why_favorite || "")}</div>
        </details>
        <details>
          <summary>AI Data Auditor</summary>
          <div class="details-body">${escapeHtml(audit.full_data_audit_text || audit.short_user_warning || "нет данных")}<br>${escapeHtml((audit.main_data_problems || []).join("; ") || "критичных проблем не найдено")}<br>Проверить вручную: ${escapeHtml((ai.manual_checks || []).join("; ") || "нет обязательных проверок")}</div>
        </details>
        <details>
          <summary>AI Draft Analyst</summary>
          <div class="details-body">${escapeHtml(draft.summary || "нет полного драфта")}<br>Линии: ${escapeHtml(draft.lanes || "нет данных")}<br>Синергия: ${escapeHtml(draft.synergy || "нет данных")}<br>Контрпики: ${escapeHtml(draft.counters || "нет данных")}<br>Win conditions: ${escapeHtml(formatWinConditions(draft.win_conditions))}</div>
        </details>
        <details>
          <summary>AI External Context</summary>
          <div class="details-body">${escapeHtml(ai.external_context_summary || "Подтвержденный внешний контекст не найден.")}</div>
        </details>
        <details>
          <summary>AI Forecast Critic</summary>
          <div class="details-body">${escapeHtml(risks.full_critic_text || risks.short_critic_summary || "риски не выделены")}<br>Сценарий победы андердога: ${escapeHtml(ai.scenario_where_underdog_wins || "нет данных")}<br>Хрупкие предположения: ${escapeHtml((risks.fragile_assumptions || []).join("; ") || "нет данных")}</div>
        </details>
      `;
    }

    function formatWinConditions(value) {
      if (!value) return "нет данных";
      if (typeof value === "string") return value;
      return Object.entries(value).map(([team, text]) => `${team}: ${text}`).join("; ");
    }

    function laneSummary(lane) {
      if (!lane) return "нет данных";
      return `Radiant ${pct(lane.lane_score_radiant || 0)} · Dire ${pct(lane.lane_score_dire || 0)} · mid: ${lane.mid_result?.expected_lane_outcome || "неизвестно"}`;
    }

    function deltaSummary(delta) {
      const value = Number(delta || 0);
      if (Math.abs(value) < 0.03) return "примерно равно";
      return value > 0 ? `преимущество Team A (${value.toFixed(2)})` : `преимущество Team B (${Math.abs(value).toFixed(2)})`;
    }

    function renderInsights(prediction) {
      const leader = prediction.team_a_probability >= prediction.team_b_probability ? prediction.team_a : prediction.team_b;
      const positive = prediction.criteria
        .filter((criterion) => !isInformational(criterion) && criterion.available)
        .filter((criterion) => leader === prediction.team_a ? criterion.advantage > 0.03 : criterion.advantage < -0.03)
        .sort((x, y) => Math.abs(y.contribution) - Math.abs(x.contribution))
        .slice(0, 4);
      $("whyList").innerHTML = positive.length
        ? positive.map((criterion) => `<li>${escapeHtml(criterion.label)}: преимущество ${escapeHtml(leader)}.</li>`).join("")
        : `<li>Ключевые факторы близки к нейтральным.</li>`;

      const risks = [
        ...(prediction.data_quality?.blocking_issues || []),
        ...(prediction.data_quality?.missing_data || []).slice(0, 3),
        ...prediction.criteria
          .filter((criterion) => !criterion.available)
          .slice(0, 3)
          .map((criterion) => `${criterion.label}: недостаточно данных.`),
        ...(prediction.notes || []).slice(0, 3)
      ];
      $("riskList").innerHTML = risks.length
        ? risks.map((note) => `<li>${escapeHtml(note)}</li>`).join("")
        : `<li>Критичных предупреждений нет.</li>`;
    }

    function isInformational(criterion) {
      return INFORMATIONAL_CRITERIA.has(criterion.key);
    }

    function categoryOf(criterion) {
      if (criterion.key.startsWith("draft_") || criterion.key.startsWith("hero_stats_")) return "draft";
      return CATEGORY_BY_KEY[criterion.key] || "team";
    }

    function normalizedPercents(criterion) {
      const a = Number(criterion.team_a_percent);
      const b = Number(criterion.team_b_percent);
      const total = a + b;
      if (Number.isFinite(total) && total > 0) {
        const normalizedA = Math.max(0, Math.min(100, (a / total) * 100));
        return { a: normalizedA, b: 100 - normalizedA };
      }
      const fromAdvantage = Math.max(0, Math.min(100, ((Number(criterion.advantage) || 0) + 1) * 50));
      return { a: fromAdvantage, b: 100 - fromAdvantage };
    }

    function criterionShortStatus(criterion) {
      const average = (Number(criterion.team_a_percent || 0) + Number(criterion.team_b_percent || 0)) / 2;
      if (criterion.available && average >= 80) return "успешно";
      if (average >= 40) return "частично";
      return "нет данных";
    }

    function criterionStatus(criterion) {
      const status = criterionShortStatus(criterion);
      const details = criterion.explanation ? ` ${criterion.explanation}` : "";
      return `${status}.${details}`;
    }

    function modeLabel(mode) {
      return {
        pre_draft: "до драфта",
        draft_in_progress: "драфт идёт",
        post_draft: "после драфта",
        live_stub: "live",
        post_match_review_stub: "разбор после матча"
      }[mode] || mode;
    }

    function qualityLevel(score) {
      const value = Number(score || 0);
      if (value >= 85) return "high";
      if (value >= 60) return "medium";
      if (value >= 35) return "low";
      return "critical";
    }

    function qualityClass(score) {
      const level = qualityLevel(score);
      return level === "high" || level === "medium" ? "ok" : "warn";
    }

    function aiSettings() {
      const mode = $("aiMode").value;
      return {
        AI_ENABLED: $("aiEnabled").value,
        AI_PROVIDER: $("aiProvider").value,
        AI_MODEL: mode === "premium" ? "gpt-5.5-pro" : ($("aiModel").value || "gpt-5.5"),
        AI_MODEL_PREMIUM: "gpt-5.5-pro",
        AI_REASONING_EFFORT: $("aiReasoning").value,
        AI_API_KEY: $("aiApiKey").value,
        AI_TIMEOUT: $("aiTimeout").value,
        AI_MOCK_MODE: $("aiProvider").value === "mock" ? "true" : "false"
      };
    }

    function maskKey(value) {
      const key = String(value || "").trim();
      if (!key) return "";
      if (key.length <= 8) return `${key.slice(0, 2)}...${key.slice(-2)}`;
      return `${key.slice(0, 3)}...${key.slice(-4)}`;
    }

    async function checkAIConnection() {
      $("aiConnectionStatus").textContent = "Проверяю подключение ИИ...";
      try {
        const response = await fetch("/api/check-ai", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ai_settings: aiSettings() })
        });
        const status = await response.json();
        if (!response.ok) throw new Error(status.error || "Не удалось проверить ИИ");
        $("aiConnectionStatus").textContent = status.message || "Статус ИИ получен.";
        $("aiKeyMask").textContent = status.masked_key ? `Ключ: ${status.masked_key}` : "Ключ не указан. Полный ключ не показывается.";
        $("aiBadge").className = `chip ${status.connected ? "ok" : "warn"}`;
        $("aiBadge").textContent = `ИИ: ${status.connected ? "подключен" : status.status === "mock" ? "mock/отключен" : "отключен"}`;
      } catch (error) {
        $("aiConnectionStatus").textContent = "Ошибка подключения ИИ. Проверьте ключ и модель.";
      }
    }

    function addExternalContext() {
      const sourceName = $("contextSourceName").value.trim();
      const sourceUrl = $("contextSourceUrl").value.trim();
      const summary = $("contextSummary").value.trim();
      if (!sourceName || !sourceUrl || !summary) {
        $("externalContextList").textContent = "Укажи источник, ссылку и краткое описание. Без источника факт не будет добавлен.";
        return;
      }
      const published = Date.parse($("contextPublishedAt").value);
      const item = {
        source_name: sourceName,
        source_url: sourceUrl,
        published_at: Number.isFinite(published) ? Math.floor(published / 1000) : null,
        team: $("contextTeam").value.trim(),
        context_type: $("contextType").value,
        summary,
        confidence: Number($("contextConfidence").value || 0.6),
        raw_text_excerpt: ""
      };
      externalContexts.push(item);
      renderExternalContext(externalContexts);
      $("externalContextList").textContent = `Добавлено источников: ${externalContexts.length}`;
      for (const id of ["contextSourceName", "contextSourceUrl", "contextPublishedAt", "contextTeam", "contextSummary"]) $(id).value = "";
    }

    async function exportReport(format) {
      if (!lastPrediction) {
        $("exportOutput").value = "Сначала сделай прогноз.";
        return;
      }
      const response = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ format, prediction: lastPrediction })
      });
      const data = await response.json();
      $("exportOutput").value = response.ok ? data.content : (data.error || "Ошибка экспорта");
    }

    function applyViewSettings() {
      document.body.classList.toggle("compact", $("viewDensity").value === "compact");
      document.body.classList.toggle("hide-technical", $("showTechnical").value !== "true");
      document.body.classList.toggle("hide-ai", $("showAi").value !== "true");
      document.body.classList.toggle("debug", $("debugJson").value === "true");
    }

    function clearAll() {
      for (const id of ["teamAId", "teamBId", "teamAName", "teamBName", "draftA", "draftB", "matchId", "oddsA", "oddsB"]) $(id).value = "";
      $("sideA").value = "unknown";
      $("summary").textContent = "Матч не выбран";
      $("matchTitle").textContent = "Матч не выбран";
      $("matchMetaSummary").textContent = "Выбери live/ближайший матч слева или введи команды вручную.";
      $("modeBadge").className = "chip warn";
      $("modeBadge").textContent = "режим: ожидание";
      $("dataBadge").className = "chip warn";
      $("dataBadge").textContent = "данные: ожидание";
      $("aiBadge").className = "chip warn";
      $("aiBadge").textContent = "ИИ: отключен";
      $("calibrationBadge").className = "chip warn";
      $("calibrationBadge").textContent = "калибровка: heuristic";
      $("leagueValue").textContent = "нет данных";
      $("timeValue").textContent = "нет данных";
      $("seriesValue").textContent = "нет данных";
      $("patchValue").textContent = "не указан";
      $("probabilityNotice").className = "notice";
      $("probabilityNotice").textContent = "Вероятность модели, не гарантия результата.";
      $("confidence").textContent = "Ожидание данных";
      setForecastTeams("-", "-", 0.5, 0.5);
      $("criteria").innerHTML = `<div class="empty">После расчёта здесь появятся ключевые преимущества по каждому фактору.</div>`;
      $("dataQuality").innerHTML = `<div class="empty">Статус источников появится после прогноза.</div>`;
      $("draftBreakdown").innerHTML = `<div class="empty">После расчёта здесь появятся линии, синергия, контрпики, комфорт и win conditions.</div>`;
      $("draftDelta").innerHTML = `<div class="empty">Драфт еще не доступен. Показывается только pre-draft прогноз.</div>`;
      $("aiAnalysis").innerHTML = `<div class="empty">После прогноза здесь появится объяснение, проверка данных, внешний контекст и критика прогноза.</div>`;
      $("externalContextPanel").innerHTML = `<div class="empty">Подтвержденный внешний контекст не найден.</div>`;
      $("exportOutput").value = "";
      $("rawJson").textContent = "Debug JSON скрыт по умолчанию.";
      $("dataChips").innerHTML = `<span class="chip warn">Ожидается расчёт</span>`;
      $("whyList").innerHTML = `<li>Нет рассчитанного прогноза.</li>`;
      $("riskList").innerHTML = `<li>Нет рассчитанного прогноза.</li>`;
      $("draftStatus").textContent = "Нет выбранного матча.";
      renderLineup("radiantLineup", []);
      renderLineup("direLineup", []);
      selectedMatchId = null;
      selectedLineups = null;
      selectedMatchMeta = null;
      lastPrediction = null;
      externalContexts = [];
      $("externalContextList").textContent = "Подтвержденный внешний контекст не найден.";
      document.querySelectorAll(".match").forEach((node) => node.classList.remove("selected"));
      setStatus("Готов к прогнозу");
    }

    $("refreshMatches").addEventListener("click", loadMatches);
    $("updateDatabase").addEventListener("click", updateDatabase);
    $("refreshDraft").addEventListener("click", () => loadDraft($("matchId").value || selectedMatchId));
    $("matchLimit").addEventListener("change", loadMatches);
    $("predict").addEventListener("click", predict);
    $("clear").addEventListener("click", clearAll);
    $("checkAi").addEventListener("click", checkAIConnection);
    $("addContext").addEventListener("click", addExternalContext);
    $("exportMarkdown").addEventListener("click", () => exportReport("markdown"));
    $("exportJson").addEventListener("click", () => exportReport("json"));
    for (const id of ["viewDensity", "showTechnical", "showAi", "debugJson"]) {
      $(id).addEventListener("change", applyViewSettings);
    }
    $("aiMode").addEventListener("change", () => {
      $("aiModel").value = $("aiMode").value === "premium" ? "gpt-5.5-pro" : "gpt-5.5";
    });
    document.querySelectorAll(".tab").forEach((button) => {
      button.addEventListener("click", () => {
        activeTab = button.dataset.tab;
        document.querySelectorAll(".tab").forEach((node) => node.classList.toggle("active", node === button));
        if (lastPrediction) renderFactors(lastPrediction);
      });
    });
    applyViewSettings();
    checkAIConnection();
    loadDatabaseStatus();
    loadMatches();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
