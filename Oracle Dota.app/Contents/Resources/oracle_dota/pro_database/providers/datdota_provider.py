from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..database import SourceStatus
from .http import HttpJsonClient, ProviderHttpConfig


@dataclass
class DatDotaProvider:
    base_url: str | None = None
    http: HttpJsonClient = field(default_factory=lambda: HttpJsonClient(ProviderHttpConfig(timeout_seconds=20, retries=2, backoff_seconds=1.0)))
    name: str = "datdota"
    last_error: str | None = None

    def status(self) -> SourceStatus:
        if not self.base_url:
            return SourceStatus(self.name, False, False, ["pro hero stats", "draft stats", "patch meta", "team/player stats"], None)
        return SourceStatus(self.name, self.last_error is None, self.last_error is None, [] if self.last_error is None else ["источник недоступен"], self.last_error)

    def fetch_recent(self, since_match_id: int | None = None) -> list[dict[str, Any]]:
        return self.fetch_recent_pro_matches(100, since_match_id)

    def fetch_recent_pro_matches(self, limit: int, cursor: int | None = None) -> list[dict[str, Any]]:
        if not self.base_url:
            return []
        rows = self.http.get(f"{self.base_url.rstrip('/')}/matches?limit={limit}")
        return rows if isinstance(rows, list) else []

    def fetch_match_details(self, match_id: int) -> dict[str, Any]:
        if not self.base_url:
            raise RuntimeError("DatDota endpoint не настроен.")
        payload = self.http.get(f"{self.base_url.rstrip('/')}/matches/{match_id}")
        return payload if isinstance(payload, dict) else {}

    def fetch_team_stats(self, team: str | int) -> dict[str, Any]:
        return self._optional(f"/teams/{team}")

    def fetch_player_stats(self, player: str | int) -> dict[str, Any]:
        return self._optional(f"/players/{player}")

    def fetch_hero_stats(self, patch: str) -> dict[str, Any]:
        return self._optional(f"/heroes?patch={patch}")

    def fetch_draft_stats(self, patch: str) -> dict[str, Any]:
        return self._optional(f"/drafts?patch={patch}")

    def _optional(self, path: str) -> dict[str, Any]:
        if not self.base_url:
            return {}
        payload = self.http.get(f"{self.base_url.rstrip()}{path}")
        return payload if isinstance(payload, dict) else {}
