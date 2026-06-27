from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from ...draft import hero_names_from_ids
from ..database import SourceStatus
from .http import HttpJsonClient, ProviderHttpConfig


@dataclass
class OpenDotaProvider:
    base_url: str = "https://api.opendota.com/api"
    http: HttpJsonClient = field(default_factory=lambda: HttpJsonClient(ProviderHttpConfig(timeout_seconds=20, retries=3, backoff_seconds=0.8)))
    name: str = "opendota"
    api_key: str | None = field(default_factory=lambda: os.environ.get("OPENDOTA_API_KEY") or None)
    last_error: str | None = None
    last_progress: dict[str, int] = field(default_factory=dict)

    def _with_key(self, url: str) -> str:
        # API-ключ снимает дневной лимит 2000 и даёт 1200 запросов/мин — без него
        # собрать 10k+ матчей с деталями невозможно.
        if not self.api_key:
            return url
        sep = "&" if "?" in url else "?"
        return f"{url}{sep}api_key={self.api_key}"

    def get_provider_status(self) -> SourceStatus:
        return SourceStatus(
            name=self.name,
            configured=True,
            available=self.last_error is None,
            missing_capabilities=["подтвержденные роли и линии", "рынок", "официальные составы"] if self.last_error is None else ["источник временно недоступен"],
            last_error=self.last_error,
        )

    def status(self) -> SourceStatus:
        return self.get_provider_status()

    def fetch_recent(self, since_match_id: int | None = None) -> list[dict[str, Any]]:
        return self.fetch_matches_until_target_count(100, before_match_id=since_match_id)["matches"]

    def fetch_recent_pro_matches(self, limit: int = 100, before_match_id: int | None = None) -> list[dict[str, Any]]:
        # ВАЖНО: курсор уходит в API через ?less_than_match_id=, иначе /proMatches
        # всегда отдаёт одни и те же ~100 свежих матчей и сбор упирается в 100.
        url = f"{self.base_url}/proMatches"
        if before_match_id:
            url = f"{url}?less_than_match_id={int(before_match_id)}"
        rows = self.http.get(self._with_key(url))
        if not isinstance(rows, list):
            raise RuntimeError("OpenDota вернул неожиданный формат списка proMatches.")
        return rows[:limit]

    def fetch_match_details(self, match_id: str | int) -> dict[str, Any]:
        payload = self.http.get(self._with_key(f"{self.base_url}/matches/{match_id}"))
        if not isinstance(payload, dict):
            raise RuntimeError(f"OpenDota вернул неожиданный формат details для match_id={match_id}.")
        return payload

    def fetch_matches_until_target_count(self, target_count: int, before_match_id: int | None = None) -> dict[str, Any]:
        collected: list[dict[str, Any]] = []
        errors = 0
        duplicates = 0
        seen: set[int] = set()
        cursor = before_match_id
        while len(collected) < target_count:
            pro_rows = self.fetch_recent_pro_matches(limit=min(100, target_count - len(collected)), before_match_id=cursor)
            if not pro_rows:
                break
            for row in pro_rows:
                match_id = int(row.get("match_id", 0) or 0)
                if match_id <= 0:
                    continue
                cursor = match_id
                if match_id in seen:
                    duplicates += 1
                    continue
                seen.add(match_id)
                try:
                    detail = self.fetch_match_details(match_id)
                except Exception as exc:
                    errors += 1
                    self.last_error = str(exc)
                    continue
                collected.append(normalize_opendota_match({**row, **detail}))
                if len(collected) >= target_count:
                    break
            if len(pro_rows) < 2:
                break
        self.last_progress = {
            "получено_match_ids": len(seen),
            "загружено_деталей": len(collected),
            "дублей": duplicates,
            "ошибок": errors,
        }
        if errors == 0:
            self.last_error = None
        return {"matches": collected, "progress": self.last_progress}


def normalize_opendota_match(raw_match: dict[str, Any]) -> dict[str, Any]:
    players = []
    for player in raw_match.get("players") or []:
        if not isinstance(player, dict):
            continue
        hero_id = _int(player.get("hero_id"))
        slot = _int(player.get("player_slot")) or 0
        team_id = _int(raw_match.get("radiant_team_id")) if slot < 128 else _int(raw_match.get("dire_team_id"))
        hero_name = hero_names_from_ids([hero_id or 0])[0] if hero_id else ""
        lane_role = _int(player.get("lane_role"))
        role = _role_from_lane_role(lane_role)
        players.append(
            {
                "account_id": _int(player.get("account_id")),
                "name": player.get("name") or player.get("personaname") or "",
                "team_id": team_id,
                "team_name": raw_match.get("radiant_name") if slot < 128 else raw_match.get("dire_name"),
                "hero_id": hero_id,
                "hero_name": hero_name,
                "role": role,
                "role_source": "opendota_lane_role" if role else "",
                "role_confidence": 0.85 if role else 0.0,
                "lane": _lane_from_lane_role(lane_role),
                "lane_source": "opendota_lane_role" if lane_role else "",
                "lane_confidence": 0.85 if lane_role else 0.0,
                "kills": _int(player.get("kills")),
                "deaths": _int(player.get("deaths")),
                "assists": _int(player.get("assists")),
                "gpm": _int(player.get("gold_per_min")),
                "xpm": _int(player.get("xp_per_min")),
                "source_confidence": 0.8,
            }
        )
    return {
        "match_id": _int(raw_match.get("match_id")),
        "start_time": _int(raw_match.get("start_time")),
        "radiant_team_id": _int(raw_match.get("radiant_team_id")),
        "dire_team_id": _int(raw_match.get("dire_team_id")),
        "radiant_name": raw_match.get("radiant_name") or "",
        "dire_name": raw_match.get("dire_name") or "",
        "radiant_win": raw_match.get("radiant_win"),
        "duration": _int(raw_match.get("duration")),
        "league_id": _int(raw_match.get("leagueid") or raw_match.get("league_id")),
        "radiant_score": _int(raw_match.get("radiant_score")),
        "dire_score": _int(raw_match.get("dire_score")),
        "picks_bans": raw_match.get("picks_bans") or [],
        "players": players,
    }


def _role_from_lane_role(lane_role: int | None) -> str:
    return {1: "carry", 2: "mid", 3: "offlane", 4: "soft_support", 5: "hard_support"}.get(lane_role or 0, "")


def _lane_from_lane_role(lane_role: int | None) -> str:
    return {1: "safelane", 2: "midlane", 3: "offlane", 4: "roaming", 5: "safelane"}.get(lane_role or 0, "")


def _int(value: Any) -> int | None:
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return parsed if parsed != 0 else None
