from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from ..draft import hero_names_from_ids
from ..market.odds import PandaScoreClient
from ..models import PlayerHeroPick
from ..opendota import OpenDotaClient


SecretGetter = Callable[[str, str], str | None]


def load_matches(
    limit: int,
    *,
    cache_dir: str | Path,
    pandascore_secret_getter: SecretGetter | None = None,
    opendota_client: OpenDotaClient | None = None,
) -> list[dict[str, Any]]:
    client = opendota_client or OpenDotaClient(cache_dir=cache_dir, use_cache=True)
    live_matches = load_live_matches(limit, cache_dir=cache_dir)
    pandascore_matches = load_pandascore_matches(limit, pandascore_secret_getter=pandascore_secret_getter)
    live_ids = {safe_int(match.get("match_id"), 0) for match in live_matches}
    known_pairs = {match_pair_key(match) for match in live_matches}
    pandascore_unique = [match for match in pandascore_matches if match_pair_key(match) not in known_pairs]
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
            "status": match_status(match.start_time, match.duration_seconds, now),
            "source": "OpenDota proMatches",
        }
        for match in matches
        if match.match_id not in live_ids
    ]
    return [*live_matches, *pandascore_unique, *recent_matches][:limit]


def load_live_matches(limit: int, *, cache_dir: str | Path) -> list[dict[str, Any]]:
    client = OpenDotaClient(
        cache_dir=cache_dir,
        cache_ttl_seconds=20,
        use_cache=True,
        request_timeout_seconds=10,
    )
    payload = client.get_live_matches()
    matches: list[dict[str, Any]] = []
    for item in payload:
        normalized = live_match_payload(item)
        if normalized is not None:
            matches.append(normalized)
    matches.sort(key=lambda row: (safe_int(row.get("league_id"), 0) <= 0, -safe_int(row.get("sort_score"), 0)))
    return matches[:limit]


def load_pandascore_matches(limit: int, *, pandascore_secret_getter: SecretGetter | None = None) -> list[dict[str, Any]]:
    key: str | None = None
    if pandascore_secret_getter is not None:
        try:
            key = pandascore_secret_getter("pandascore", "PANDASCORE_API_KEY")
        except Exception:
            key = None
    if not key:
        return []
    client = PandaScoreClient(key)
    matches: list[dict[str, Any]] = []
    for state in ("running", "upcoming"):
        try:
            rows = client.fetch_dota_matches(state, limit=limit)
        except Exception:
            continue
        for row in rows:
            normalized = pandascore_match_payload(row, state)
            if normalized:
                matches.append(normalized)
    matches.sort(key=lambda row: (row.get("status") != "live", safe_int(row.get("start_time"), 0) or 9_999_999_999))
    return matches[:limit]


def load_match_detail_payload(match_id: int, *, opendota_client: OpenDotaClient) -> dict[str, Any]:
    if match_id <= 0:
        raise ValueError("Не указан match_id.")
    detail = opendota_client.get_match_detail(match_id)
    lineups = lineups_from_match_detail(detail)
    if not lineups["radiant"]["heroes"] and not lineups["dire"]["heroes"]:
        return {
            "match_id": match_id,
            "available": False,
            "message": "OpenDota пока не отдал драфт для этой карты. Попробуй обновить после начала пиков.",
            "lineups": public_lineups(lineups),
        }
    return {
        "match_id": match_id,
        "available": len(lineups["radiant"]["heroes"]) == 5 and len(lineups["dire"]["heroes"]) == 5,
        "message": "Драфт и игроки загружены.",
        "lineups": public_lineups(lineups),
    }


def live_match_payload(item: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    match_id = safe_int(item.get("match_id"), 0)
    if match_id <= 0:
        return None
    lineups = lineups_from_live_match(item)
    radiant_team_id = safe_int(item.get("team_id_radiant"), 0) or team_id_from_lineup(lineups["radiant"]["players"])
    dire_team_id = safe_int(item.get("team_id_dire"), 0) or team_id_from_lineup(lineups["dire"]["players"])
    if radiant_team_id <= 0 or dire_team_id <= 0:
        return None
    radiant_name = optional_text(item.get("team_name_radiant")) or team_name_from_lineup(lineups["radiant"]["players"]) or f"Team {radiant_team_id}"
    dire_name = optional_text(item.get("team_name_dire")) or team_name_from_lineup(lineups["dire"]["players"]) or f"Team {dire_team_id}"
    duration_seconds = max(0, safe_int(item.get("game_time"), 0))
    series_id = safe_int(item.get("series_id"), 0)
    radiant_score = safe_int(item.get("radiant_score"), 0)
    dire_score = safe_int(item.get("dire_score"), 0)
    current_map = {
        "match_id": match_id,
        "label": current_map_label(item, match_id),
        "duration_seconds": duration_seconds,
        "radiant_score": radiant_score,
        "dire_score": dire_score,
        "radiant_lead": safe_int(item.get("radiant_lead"), 0),
        "draft_complete": lineups_are_full(lineups),
        "lineups": public_lineups(lineups),
    }
    return {
        "match_id": match_id,
        "series": {
            "series_id": series_id,
            "label": f"Серия {series_id}" if series_id else "Серия не указана",
            "radiant_name": radiant_name,
            "dire_name": dire_name,
            "radiant_team_id": radiant_team_id,
            "dire_team_id": dire_team_id,
        },
        "current_map": current_map,
        "radiant_team_id": radiant_team_id,
        "dire_team_id": dire_team_id,
        "radiant_name": radiant_name,
        "dire_name": dire_name,
        "radiant_win": None,
        "duration_seconds": duration_seconds,
        "start_time": safe_int(item.get("activate_time"), 0),
        "status": "live",
        "source": "OpenDota Live",
        "league_id": safe_int(item.get("league_id"), 0),
        "series_id": series_id,
        "sort_score": safe_int(item.get("sort_score"), 0),
        "radiant_score": radiant_score,
        "dire_score": dire_score,
        "radiant_lead": safe_int(item.get("radiant_lead"), 0),
        "spectators": safe_int(item.get("spectators"), 0),
        "lineups": public_lineups(lineups),
    }


def pandascore_match_payload(item: dict[str, Any], state: str) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    match_id = safe_int(item.get("id"), 0)
    opponents = item.get("opponents")
    teams: list[dict[str, Any]] = []
    if isinstance(opponents, list):
        for row in opponents:
            opponent = row.get("opponent") if isinstance(row, dict) else None
            if isinstance(opponent, dict):
                teams.append(opponent)
    if len(teams) < 2:
        return None
    radiant_name = optional_text(teams[0].get("name")) or f"Team {teams[0].get('id') or 0}"
    dire_name = optional_text(teams[1].get("name")) or f"Team {teams[1].get('id') or 0}"
    start_time = parse_iso_timestamp(item.get("begin_at") or item.get("scheduled_at"))
    status = "live" if state == "running" or item.get("status") == "running" else "soon"
    series_id = safe_int((item.get("serie") or {}).get("id") if isinstance(item.get("serie"), dict) else item.get("serie_id"), 0)
    league_id = safe_int((item.get("league") or {}).get("id") if isinstance(item.get("league"), dict) else item.get("league_id"), 0)
    return {
        "match_id": match_id,
        "series": {
            "series_id": series_id,
            "label": optional_text((item.get("serie") or {}).get("full_name") if isinstance(item.get("serie"), dict) else None) or (f"Серия {series_id}" if series_id else "Серия PandaScore"),
            "radiant_name": radiant_name,
            "dire_name": dire_name,
            "radiant_team_id": safe_int(teams[0].get("id"), 0),
            "dire_team_id": safe_int(teams[1].get("id"), 0),
        },
        "current_map": {
            "match_id": match_id,
            "label": "Текущая серия PandaScore" if status == "live" else "Ближайшая серия PandaScore",
            "duration_seconds": 0,
            "radiant_score": None,
            "dire_score": None,
            "radiant_lead": 0,
            "draft_complete": False,
            "lineups": public_lineups(empty_lineups()),
        },
        "radiant_team_id": safe_int(teams[0].get("id"), 0),
        "dire_team_id": safe_int(teams[1].get("id"), 0),
        "radiant_name": radiant_name,
        "dire_name": dire_name,
        "radiant_win": None,
        "duration_seconds": 0,
        "start_time": start_time,
        "status": status,
        "source": "PandaScore",
        "source_provider": "pandascore",
        "can_load_detail": False,
        "league_id": league_id,
        "series_id": series_id,
        "sort_score": 0,
        "radiant_score": None,
        "dire_score": None,
        "radiant_lead": 0,
        "spectators": 0,
        "lineups": public_lineups(empty_lineups()),
    }


def current_map_label(item: dict[str, Any], match_id: int) -> str:
    for key in ("game_number", "map_number", "game", "map"):
        value = safe_int(item.get(key), 0)
        if value > 0:
            return f"Карта {value}"
    return f"Текущая карта {match_id}"


def lineups_from_live_match(match: dict[str, Any]) -> dict[str, dict[str, Any]]:
    radiant_players: list[dict[str, Any]] = []
    dire_players: list[dict[str, Any]] = []
    players = match.get("players")
    if isinstance(players, list):
        for player in players:
            if not isinstance(player, dict):
                continue
            hero_id = safe_int(player.get("hero_id"), 0)
            if hero_id <= 0:
                continue
            team = safe_int(player.get("team"), 0)
            team_slot = max(1, safe_int(player.get("team_slot"), 1))
            row = {
                "player_name": player_name(player),
                "account_id": safe_int(player.get("account_id"), 0),
                "hero_id": hero_id,
                "hero_name": hero_names_from_ids([hero_id])[0],
                "slot": team_slot - 1 if team == 0 else 127 + team_slot,
                "lane_role": safe_int(player.get("lane_role"), 0),
                "team_id": safe_int(player.get("team_id"), 0),
                "team_name": optional_text(player.get("team_name")) or "",
            }
            if team == 0:
                radiant_players.append(row)
            else:
                dire_players.append(row)
    return {"radiant": lineup_side(radiant_players), "dire": lineup_side(dire_players)}


def lineups_from_match_detail(detail: dict[str, Any]) -> dict[str, dict[str, Any]]:
    radiant_players: list[dict[str, Any]] = []
    dire_players: list[dict[str, Any]] = []
    players = detail.get("players")
    if isinstance(players, list):
        for player in players:
            if not isinstance(player, dict):
                continue
            hero_id = safe_int(player.get("hero_id"), 0)
            if hero_id <= 0:
                continue
            row = {
                "player_name": player_name(player),
                "account_id": safe_int(player.get("account_id"), 0),
                "hero_id": hero_id,
                "hero_name": hero_names_from_ids([hero_id])[0],
                "slot": safe_int(player.get("player_slot"), 0),
                "lane_role": safe_int(player.get("lane_role"), 0),
            }
            if row["slot"] < 128:
                radiant_players.append(row)
            else:
                dire_players.append(row)
    return {"radiant": lineup_side(radiant_players), "dire": lineup_side(dire_players)}


def lineups_from_payload(payload: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(payload, dict):
        return empty_lineups()
    result: dict[str, dict[str, Any]] = {}
    for side in ("radiant", "dire"):
        side_payload = payload.get(side)
        players_payload = side_payload.get("players") if isinstance(side_payload, dict) else None
        players: list[dict[str, Any]] = []
        if isinstance(players_payload, list):
            for index, player in enumerate(players_payload):
                if not isinstance(player, dict):
                    continue
                hero_id = safe_int(player.get("hero_id"), 0)
                if hero_id <= 0:
                    continue
                players.append(
                    {
                        "player_name": player_name(player),
                        "account_id": safe_int(player.get("account_id"), 0),
                        "hero_id": hero_id,
                        "hero_name": optional_text(player.get("hero_name")) or hero_names_from_ids([hero_id])[0],
                        "slot": index if side == "radiant" else 128 + index,
                        "lane_role": safe_int(player.get("lane_role"), 0),
                    }
                )
        result[side] = lineup_side(players)
    return result


def empty_lineups() -> dict[str, dict[str, Any]]:
    return {"radiant": lineup_side([]), "dire": lineup_side([])}


def lineups_are_full(lineups: dict[str, dict[str, Any]]) -> bool:
    return len(lineups["radiant"]["heroes"]) == 5 and len(lineups["dire"]["heroes"]) == 5


def lineup_side(players: list[dict[str, Any]]) -> dict[str, Any]:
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


def public_lineups(lineups: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        side: {
            "players": payload["players"],
            "heroes": payload["heroes"],
            "hero_ids": payload["hero_ids"],
        }
        for side, payload in lineups.items()
    }


def player_name(player: dict[str, Any]) -> str:
    for key in ("name", "personaname", "player_name"):
        value = optional_text(player.get(key))
        if value:
            return value
    account_id = safe_int(player.get("account_id"), 0)
    return f"Игрок {account_id}" if account_id else "Игрок неизвестен"


def team_id_from_lineup(players: list[dict[str, Any]]) -> int:
    counts: dict[int, int] = {}
    for player in players:
        team_id = safe_int(player.get("team_id"), 0)
        if team_id > 0:
            counts[team_id] = counts.get(team_id, 0) + 1
    return max(counts.items(), key=lambda item: item[1])[0] if counts else 0


def team_name_from_lineup(players: list[dict[str, Any]]) -> str | None:
    counts: dict[str, int] = {}
    for player in players:
        team_name = optional_text(player.get("team_name"))
        if team_name:
            counts[team_name] = counts.get(team_name, 0) + 1
    return max(counts.items(), key=lambda item: item[1])[0] if counts else None


def match_status(start_time: int, duration_seconds: int, now: int) -> str:
    if start_time > now:
        return "soon"
    if duration_seconds <= 0 and now - start_time < 10_800:
        return "live"
    if duration_seconds > 0 and start_time <= now <= start_time + duration_seconds + 900:
        return "live"
    return "recent"


def parse_iso_timestamp(value: Any) -> int:
    text = str(value or "").strip()
    if not text:
        return 0
    try:
        return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp())
    except ValueError:
        return 0


def match_pair_key(match: dict[str, Any]) -> tuple[str, str]:
    names = sorted([str(match.get("radiant_name") or "").strip().lower(), str(match.get("dire_name") or "").strip().lower()])
    return (names[0], names[1]) if len(names) == 2 else ("", "")


def optional_text(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def safe_int(value: Any, default: int) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default
