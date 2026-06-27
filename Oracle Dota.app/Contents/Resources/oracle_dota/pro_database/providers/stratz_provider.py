from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from ..database import SourceStatus
from .http import HttpJsonClient, ProviderHttpConfig, ProviderHttpError


MATCH_DETAILS_QUERY = """
query Match($id: Long!) {
  match(id: $id) {
    id
    startDateTime
    players { steamAccountId heroId position lane }
  }
}
"""

STRATZ_HEALTH_QUERY = """
query OracleDotaHealth {
  constants {
    heroes {
      id
    }
  }
}
"""


@dataclass
class StratzProvider:
    api_key: str | None = None
    endpoint: str = "https://api.stratz.com/graphql"
    http: HttpJsonClient = field(default_factory=lambda: HttpJsonClient(ProviderHttpConfig(timeout_seconds=25, retries=3, backoff_seconds=1.0)))
    name: str = "stratz"
    last_error: str | None = None
    last_success_at: int | None = None

    def __post_init__(self) -> None:
        if self.api_key is None:
            self.api_key = os.environ.get("STRATZ_API_KEY", "").strip() or None
        self.api_key = normalize_stratz_token(self.api_key)

    def get_provider_status(self) -> SourceStatus:
        if not self.api_key:
            return SourceStatus(self.name, False, False, ["подтвержденные роли и линии", "lane data", "hero stats", "player comfort"], None)
        return SourceStatus(self.name, self.last_error is None, self.last_error is None, [] if self.last_error is None else ["источник вернул ошибку"], self.last_error)

    def status(self) -> SourceStatus:
        return self.get_provider_status()

    def fetch_recent(self, since_match_id: int | None = None) -> list[dict[str, Any]]:
        return []

    def fetch_match_details(self, match_id: int) -> dict[str, Any]:
        return self._graphql(MATCH_DETAILS_QUERY, {"id": match_id})

    def fetch_pro_matches(self, limit: int, cursor: str | None = None) -> dict[str, Any]:
        query = "query { matches(request:{take:%d}) { id startDateTime } }" % limit
        return self._graphql(query, {})

    def fetch_team_recent_matches(self, team_id: int, before_timestamp: int) -> dict[str, Any]:
        return self._graphql("query TeamMatches($team:Int!){ team(id:$team){ matches { id } } }", {"team": team_id})

    def fetch_player_recent_matches(self, account_id: int, before_timestamp: int) -> dict[str, Any]:
        return self._graphql("query Player($id:Long!){ player(steamAccountId:$id){ matches { id } } }", {"id": account_id})

    def fetch_hero_stats(self, patch: str) -> dict[str, Any]:
        return self._graphql("query HeroStats { constants { heroes { id displayName } } }", {})

    def check_connection(self) -> dict[str, Any]:
        return self._graphql(STRATZ_HEALTH_QUERY, {})

    def fetch_lane_or_role_data(self, match_id: int) -> dict[int, dict[str, Any]]:
        payload = self.fetch_match_details(match_id)
        players = (((payload.get("data") or {}).get("match") or {}).get("players") or [])
        result: dict[int, dict[str, Any]] = {}
        for player in players:
            account_id = int(player.get("steamAccountId") or 0)
            if account_id <= 0:
                continue
            result[account_id] = {
                "role": _stratz_role(player.get("position")),
                "lane": _stratz_lane(player.get("lane")),
                "source": "stratz",
                "confidence": 0.92,
            }
        return result

    def _graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("STRATZ API key не указан.")
        try:
            payload = self.http.post_json(
                self.endpoint,
                {"query": query, "variables": variables},
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": "OracleDota/0.2",
                    "Accept": "application/json",
                },
            )
        except ProviderHttpError as exc:
            self.last_error = "STRATZ rate limit или ошибка API." if exc.status_code == 429 else str(exc)
            raise
        if isinstance(payload, dict) and payload.get("errors"):
            self.last_error = "STRATZ вернул ошибку GraphQL."
            raise RuntimeError(self.last_error)
        self.last_error = None
        return payload


def normalize_stratz_token(value: str | None) -> str | None:
    text = str(value or "").strip().strip('"').strip("'").strip()
    if text.lower().startswith("authorization:"):
        text = text.split(":", 1)[1].strip()
    if text.lower().startswith("bearer "):
        text = text[7:].strip()
    return text or None


def _stratz_role(value: Any) -> str:
    return {1: "carry", 2: "mid", 3: "offlane", 4: "soft_support", 5: "hard_support"}.get(int(value or 0), "")


def _stratz_lane(value: Any) -> str:
    return {1: "safelane", 2: "midlane", 3: "offlane", 4: "jungle", 5: "roaming"}.get(int(value or 0), "")
