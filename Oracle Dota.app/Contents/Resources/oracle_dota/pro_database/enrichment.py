from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Any

from .database import NormalizedProMatch, ProMatchDatabase, validate_normalized_match


class DatabaseEnrichmentService:
    def __init__(self, database: ProMatchDatabase) -> None:
        self.database = database

    def enrich_from_local_raw(self, limit: int | None = None) -> dict[str, Any]:
        started = int(time.time())
        processed = 0
        changed = 0
        role_ready = 0
        lane_ready = 0
        player_stats_ready = 0
        missing_raw = 0
        errors: list[str] = []
        paths = sorted(self.database.training.root.glob("*.json"))
        if limit and limit > 0:
            paths = paths[:limit]
        for path in paths:
            processed += 1
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                raw = _load_raw(payload)
                if not raw:
                    missing_raw += 1
                    continue
                enriched, did_change = self._enrich_payload(payload, raw)
                if not did_change:
                    continue
                changed += 1
                match = NormalizedProMatch.from_dict(enriched)
                validation = validate_normalized_match(match)
                final_payload = {
                    **match.to_dict(),
                    "eligible_for_training": validation.is_valid_for_training,
                    "is_valid_for_training": validation.is_valid_for_training,
                    "training_exclusion_reasons": validation.critical_errors,
                    "validation_errors": validation.critical_errors,
                    "validation_warnings": validation.warnings,
                    "missing_fields": validation.missing_fields,
                    "quality_score": validation.quality_score,
                    "data_quality_score": validation.quality_score,
                    "updated_at": int(time.time()),
                }
                self._save(path, final_payload)
                processed_path = self.database.processed.root / path.name
                if processed_path.exists():
                    self._save(processed_path, final_payload)
                if _confirmed_roles(final_payload) >= 10:
                    role_ready += 1
                if _confirmed_lanes(final_payload) >= 10:
                    lane_ready += 1
                if _player_stats_ready(final_payload):
                    player_stats_ready += 1
            except Exception as exc:
                if len(errors) < 20:
                    errors.append(f"{path.name}: {exc}")
        return {
            "started_at": started,
            "finished_at": int(time.time()),
            "processed": processed,
            "changed": changed,
            "missing_raw": missing_raw,
            "errors": errors,
            "roles_ready": role_ready,
            "lanes_ready": lane_ready,
            "player_stats_ready": player_stats_ready,
            "roles_ratio": role_ready / max(1, changed),
            "lanes_ratio": lane_ready / max(1, changed),
            "player_stats_ratio": player_stats_ready / max(1, changed),
            "status": "ok" if not errors else "partial",
            "message": "Локальное обогащение ролей, линий и базовой статистики завершено.",
        }

    def compact_stored_matches(self, limit: int | None = None) -> dict[str, Any]:
        started = int(time.time())
        paths = sorted(self.database.training.root.glob("*.json"))
        if limit and limit > 0:
            paths = paths[:limit]
        processed = 0
        changed = 0
        errors: list[str] = []
        for path in paths:
            processed += 1
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                compacted = _compact_payload(payload)
                if compacted == payload:
                    continue
                changed += 1
                self._save(path, compacted)
                processed_path = self.database.processed.root / path.name
                if processed_path.exists():
                    self._save(processed_path, compacted)
            except Exception as exc:
                if len(errors) < 20:
                    errors.append(f"{path.name}: {exc}")
        return {
            "started_at": started,
            "finished_at": int(time.time()),
            "processed": processed,
            "changed": changed,
            "errors": errors,
            "status": "ok" if not errors else "partial",
            "message": "Компактизация training/processed завершена.",
        }

    def _enrich_payload(self, payload: dict[str, Any], raw: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        raw_players = [row for row in raw.get("players", []) if isinstance(row, dict)]
        if len(raw_players) < 10:
            return payload, False
        roles_by_key, lanes_by_key, raw_by_key = _infer_roles_and_lanes(raw_players)
        players: list[dict[str, Any]] = []
        changed = False
        radiant_team_id = _int(payload.get("radiant_team_id"))
        dire_team_id = _int(payload.get("dire_team_id"))
        for player in payload.get("players", []):
            if not isinstance(player, dict):
                continue
            key = _player_key(player)
            raw_player = _lookup_raw_player(raw_by_key, player)
            role = _lookup_value(roles_by_key, player)
            lane = _lookup_value(lanes_by_key, player)
            updated = dict(player)
            if raw_player:
                side = _side_from_raw(raw_player)
                updated["team_id"] = radiant_team_id if side == "radiant" else dire_team_id if side == "dire" else updated.get("team_id")
                updated["gpm"] = _int(raw_player.get("gold_per_min") or raw_player.get("gpm")) or updated.get("gpm")
                updated["xpm"] = _int(raw_player.get("xp_per_min") or raw_player.get("xpm")) or updated.get("xpm")
                updated["net_worth"] = _int(raw_player.get("net_worth")) or updated.get("net_worth")
                updated["hero_damage"] = _int(raw_player.get("hero_damage")) or updated.get("hero_damage")
                updated["tower_damage"] = _int(raw_player.get("tower_damage")) or updated.get("tower_damage")
                updated["healing"] = _int(raw_player.get("hero_healing") or raw_player.get("healing")) or updated.get("healing")
            if role and updated.get("role") != role:
                updated["role"] = role
                updated["role_source"] = "opendota_local_raw"
                updated["role_confidence"] = 0.88
            if lane and (updated.get("lane") != lane or float(updated.get("lane_confidence") or 0) < 0.85):
                updated["lane"] = lane
                updated["lane_source"] = "opendota_local_raw"
                updated["lane_confidence"] = 0.9
            updated["source_confidence"] = max(float(updated.get("source_confidence") or 0), 0.9 if role or lane else 0.0)
            changed = changed or updated != player
            players.append(updated)
        if not changed:
            return payload, False
        roles = {str(player.get("account_id")): player.get("role") for player in players if player.get("account_id") and player.get("role")}
        lanes = {str(player.get("account_id")): player.get("lane") for player in players if player.get("account_id") and player.get("lane")}
        report = dict(payload.get("data_quality_report") or {})
        report["roles"] = {"available": _confirmed_roles({"players": players}) >= 10, "source": "opendota_local_raw"}
        report["lanes"] = {"available": _confirmed_lanes({"players": players}) >= 10, "source": "opendota_local_raw"}
        report["player_stats"] = {"available": _player_stats_ready({"players": players}), "source": "opendota_local_raw"}
        report.setdefault("market", False)
        return {
            **payload,
            "players": players,
            "radiant_players": [player for player in players if player.get("team_id") == radiant_team_id],
            "dire_players": [player for player in players if player.get("team_id") == dire_team_id],
            "roles": roles,
            "lanes": lanes,
            "player_roles": roles,
            "lane_assignments": lanes,
            "role_confirmation_status": "confirmed" if len(roles) >= 10 else "partial",
            "lane_confirmation_status": "confirmed" if len(lanes) >= 10 else "partial",
            "data_quality_report": report,
        }, True

    def _save(self, path: Path, payload: dict[str, Any]) -> None:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _infer_roles_and_lanes(raw_players: list[dict[str, Any]]) -> tuple[dict[tuple[int, int, str], str], dict[tuple[int, int, str], str], dict[tuple[int, int, str], dict[str, Any]]]:
    roles: dict[tuple[int, int, str], str] = {}
    lanes: dict[tuple[int, int, str], str] = {}
    raw_by_key: dict[tuple[int, int, str], dict[str, Any]] = {}
    for player in raw_players:
        key = _raw_player_key(player)
        raw_by_key[key] = player
        fallback_key = (0, key[1], key[2])
        raw_by_key.setdefault(fallback_key, player)
        lane = _lane_name(_int(player.get("lane")) or _int(player.get("lane_role")))
        if lane:
            lanes[key] = lane
            lanes[fallback_key] = lane
    for side in ("radiant", "dire"):
        side_players = [player for player in raw_players if _side_from_raw(player) == side]
        assignments = _assign_side_roles(side_players)
        for player in side_players:
            key = _raw_player_key(player)
            role = assignments.get(key)
            if role:
                roles[key] = role
                roles[(0, key[1], key[2])] = role
    return roles, lanes, raw_by_key


def _assign_side_roles(players: list[dict[str, Any]]) -> dict[tuple[int, int, str], str]:
    entries = []
    for player in players:
        key = _raw_player_key(player)
        if key[1] <= 0:
            continue
        farm = float(_int(player.get("net_worth") or player.get("total_gold")) or _last_number(player.get("gold_t")) or 0)
        lane_role = _int(player.get("lane_role")) or 0
        entries.append((key, farm, lane_role))
    if len(entries) != 5:
        return {}
    cores = sorted(entries, key=lambda row: row[1], reverse=True)[:3]
    supports = sorted(entries, key=lambda row: row[1], reverse=True)[3:]
    mids = [row for row in cores if row[2] == 2]
    mid = mids[0] if len(mids) == 1 else sorted(cores, key=lambda row: row[1], reverse=True)[1]
    other_cores = sorted([row for row in cores if row is not mid], key=lambda row: row[1], reverse=True)
    supports = sorted(supports, key=lambda row: row[1], reverse=True)
    return {
        mid[0]: "mid",
        other_cores[0][0]: "carry",
        other_cores[1][0]: "offlane",
        supports[0][0]: "support",
        supports[1][0]: "hard_support",
    }


def _load_raw(payload: dict[str, Any]) -> dict[str, Any] | None:
    paths = payload.get("raw_source_paths") if isinstance(payload.get("raw_source_paths"), dict) else {}
    candidates = [Path(str(value)) for value in paths.values() if value]
    match_id = payload.get("match_id")
    if match_id:
        candidates.append(Path("data/pro_database/raw/opendota") / f"{match_id}.json.gz")
        candidates.append(Path("data/pro_database/raw/opendota") / f"{match_id}.json")
    for path in candidates:
        resolved = _resolve_raw_path(path)
        if not resolved:
            continue
        try:
            if resolved.suffix == ".gz":
                with gzip.open(resolved, "rt", encoding="utf-8") as handle:
                    data = json.load(handle)
            else:
                data = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            return data
    return None


def _resolve_raw_path(path: Path) -> Path | None:
    if path.exists():
        return path
    gz = Path(str(path) + ".gz")
    if gz.exists():
        return gz
    if path.suffix == ".json":
        gz2 = path.with_suffix(".json.gz")
        if gz2.exists():
            return gz2
    return None


def _raw_player_key(player: dict[str, Any]) -> tuple[int, int, str]:
    return (_int(player.get("account_id")) or 0, _int(player.get("hero_id")) or 0, _side_from_raw(player))


def _player_key(player: dict[str, Any]) -> tuple[int, int, str]:
    return (_int(player.get("account_id")) or 0, _int(player.get("hero_id")) or 0, _side_from_player(player))


def _lookup_value(values: dict[tuple[int, int, str], str], player: dict[str, Any]) -> str | None:
    key = _player_key(player)
    direct = values.get(key)
    if direct:
        return direct
    account_id = _int(player.get("account_id")) or 0
    hero_id = _int(player.get("hero_id")) or 0
    if account_id and hero_id:
        matches = [value for (stored_account, stored_hero, _), value in values.items() if stored_account == account_id and stored_hero == hero_id]
        if len(set(matches)) == 1:
            return matches[0]
    fallback = [value for (stored_account, stored_hero, _), value in values.items() if stored_account == 0 and stored_hero == hero_id]
    return fallback[0] if len(set(fallback)) == 1 else None


def _lookup_raw_player(raw_by_key: dict[tuple[int, int, str], dict[str, Any]], player: dict[str, Any]) -> dict[str, Any] | None:
    key = _player_key(player)
    direct = raw_by_key.get(key)
    if direct:
        return direct
    account_id = _int(player.get("account_id")) or 0
    hero_id = _int(player.get("hero_id")) or 0
    if account_id and hero_id:
        matches = [raw for (stored_account, stored_hero, _), raw in raw_by_key.items() if stored_account == account_id and stored_hero == hero_id]
        if matches:
            return matches[0]
    matches = [raw for (stored_account, stored_hero, _), raw in raw_by_key.items() if stored_account == 0 and stored_hero == hero_id]
    return matches[0] if matches else None


def _side_from_player(player: dict[str, Any]) -> str:
    slot = _int(player.get("player_slot"))
    if slot is not None:
        return "radiant" if slot < 128 else "dire"
    return ""


def _side_from_payload(player: dict[str, Any], raw_by_key: dict[tuple[int, int, str], dict[str, Any]]) -> str:
    side = _side_from_player(player)
    if side:
        return side
    hero_id = _int(player.get("hero_id")) or 0
    for _, raw_hero_id, raw_side in raw_by_key:
        if raw_hero_id == hero_id:
            return raw_side
    return ""


def _side_from_raw(player: dict[str, Any]) -> str:
    if player.get("isRadiant") is True:
        return "radiant"
    if player.get("isRadiant") is False:
        return "dire"
    slot = _int(player.get("player_slot"))
    if slot is not None:
        return "radiant" if slot < 128 else "dire"
    return ""


def _lane_name(value: int | None) -> str | None:
    return {1: "safe_lane", 2: "mid", 3: "offlane", 4: "roaming"}.get(value or 0)


def _confirmed_roles(payload: dict[str, Any]) -> int:
    return sum(1 for player in payload.get("players", []) if isinstance(player, dict) and player.get("role") and float(player.get("role_confidence") or 0) >= 0.6)


def _confirmed_lanes(payload: dict[str, Any]) -> int:
    return sum(1 for player in payload.get("players", []) if isinstance(player, dict) and player.get("lane") and float(player.get("lane_confidence") or 0) >= 0.6)


def _player_stats_ready(payload: dict[str, Any]) -> bool:
    players = [player for player in payload.get("players", []) if isinstance(player, dict)]
    return len(players) >= 10 and all(player.get("kills") is not None and player.get("gpm") is not None for player in players)


def _compact_payload(payload: dict[str, Any]) -> dict[str, Any]:
    players = []
    changed = False
    for player in payload.get("players", []):
        if not isinstance(player, dict):
            continue
        compacted = dict(player)
        useful = [
            key
            for key in ("account_id", "hero_id", "team_id", "role", "lane", "gpm", "xpm", "net_worth", "kills", "deaths", "assists")
            if compacted.get(key) not in (None, "", [], {})
        ]
        if compacted.get("available_fields") != useful:
            compacted["available_fields"] = useful
            changed = True
        missing = [key for key in ("account_id", "hero_id", "role", "lane") if compacted.get(key) in (None, "", 0)]
        if compacted.get("missing_fields") != missing:
            compacted["missing_fields"] = missing
            changed = True
        players.append(compacted)
    if not changed:
        return payload
    return {**payload, "players": players}


def _int(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _last_number(value: Any) -> int | None:
    if isinstance(value, list) and value:
        return _int(value[-1])
    return None
