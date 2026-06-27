from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

from ..database import SourceStatus
from .http import HttpJsonClient, ProviderHttpConfig, ProviderHttpError


@dataclass
class PandaScoreProvider:
    api_key: str | None = None
    base_url: str = "https://api.pandascore.co/dota2"
    http: HttpJsonClient = field(default_factory=lambda: HttpJsonClient(ProviderHttpConfig(timeout_seconds=20, retries=3, backoff_seconds=1.0)))
    name: str = "pandascore"
    last_error: str | None = None

    def __post_init__(self) -> None:
        if self.api_key is None:
            self.api_key = os.environ.get("PANDASCORE_API_KEY", "").strip() or None
        self.api_key = normalize_pandascore_token(self.api_key)

    def status(self) -> SourceStatus:
        if not self.api_key:
            return SourceStatus(self.name, False, False, ["расписание", "турниры", "составы", "статусы матчей"], None)
        return SourceStatus(self.name, self.last_error is None, self.last_error is None, [] if self.last_error is None else ["ошибка PandaScore API"], self.last_error)

    def fetch_recent(self, since_match_id: int | None = None) -> list[dict[str, Any]]:
        return []

    def fetch_upcoming_matches(self) -> list[dict[str, Any]]:
        return self._get("/matches/upcoming")

    def fetch_past_matches(self, limit: int, page: int) -> list[dict[str, Any]]:
        return self._get(f"/matches/past?per_page={limit}&page={page}")

    def fetch_match(self, match_id: int) -> dict[str, Any]:
        rows = self._get(f"/matches/{match_id}")
        return rows if isinstance(rows, dict) else {}

    def fetch_teams(self) -> list[dict[str, Any]]:
        return self._get("/teams")

    def fetch_rosters(self, team_id: int) -> dict[str, Any]:
        return self._get(f"/teams/{team_id}")

    def fetch_tournaments(self) -> list[dict[str, Any]]:
        return self._get("/tournaments")

    def check_connection(self) -> list[str]:
        self.fetch_upcoming_matches()
        available = ["schedules", "match_status", "match_mapping"]
        try:
            self.fetch_teams()
            available.extend(["teams", "rosters"])
        except ProviderHttpError as exc:
            if exc.status_code in {401, 403}:
                raise
            self.last_error = "PandaScore teams endpoint недоступен, базовое подключение работает."
        try:
            self.fetch_tournaments()
            available.append("tournaments")
        except ProviderHttpError as exc:
            if exc.status_code in {401, 403}:
                raise
            self.last_error = "PandaScore tournaments endpoint недоступен, базовое подключение работает."
        return sorted(set(available))

    def _get(self, path: str) -> Any:
        if not self.api_key:
            return []
        url = f"{self.base_url}{path}"
        try:
            payload = self.http.get(url, headers={"Authorization": f"Bearer {self.api_key}", "Accept": "application/json", "User-Agent": "OracleDota/0.2"})
        except ProviderHttpError as exc:
            if exc.status_code in {401, 403}:
                try:
                    payload = self.http.get(_with_query_token(url, self.api_key), headers={"Accept": "application/json", "User-Agent": "OracleDota/0.2"})
                except ProviderHttpError as fallback_exc:
                    self.last_error = "PandaScore rate limit или ошибка API." if fallback_exc.status_code == 429 else str(fallback_exc)
                    raise
            else:
                self.last_error = "PandaScore rate limit или ошибка API." if exc.status_code == 429 else str(exc)
                raise
        self.last_error = None
        return payload


def normalize_pandascore_token(value: str | None) -> str | None:
    text = str(value or "").strip().strip('"').strip("'").strip()
    if text.lower().startswith("authorization:"):
        text = text.split(":", 1)[1].strip()
    if text.lower().startswith("bearer "):
        text = text[7:].strip()
    parsed = _query_token(text)
    return parsed or text or None


def _query_token(value: str) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    if "=" in text and "://" not in text:
        query = parse_qs(text.lstrip("?"))
    elif "://" in text:
        query = parse_qs(urlparse(text).query)
    else:
        return None
    for name in ("token", "access_token", "api_key", "apiKey"):
        found = query.get(name)
        if found and found[0].strip():
            return found[0].strip()
    return None


def _with_query_token(url: str, token: str) -> str:
    separator = "&" if "?" in url else "?"
    return f"{url}{separator}{urlencode({'token': token})}"
