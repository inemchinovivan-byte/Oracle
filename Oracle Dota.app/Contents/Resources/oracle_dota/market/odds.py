from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlencode

from ..pro_database.providers.http import HttpJsonClient, ProviderHttpConfig


class OddsProvider(Protocol):
    name: str

    def fetch(self, match_id: int) -> dict[str, Any] | None:
        ...


@dataclass(frozen=True)
class MarketSnapshot:
    match_id: int
    team_a: str
    team_b: str
    bookmaker_count: int
    bookmakers: list[str]
    odds_a: float | None
    odds_b: float | None
    best_odds_a: float | None
    best_odds_b: float | None
    average_odds_a: float | None
    average_odds_b: float | None
    implied_probability_a: float | None
    implied_probability_b: float | None
    no_vig_probability_a: float | None
    no_vig_probability_b: float | None
    market_movement: float | None = None
    last_update: int = field(default_factory=lambda: int(time.time()))
    freshness_minutes: int | None = None
    reliability: str = "unavailable"
    warnings: list[str] = field(default_factory=list)
    provider: str = "unknown"
    matched_event: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class MarketNormalizer:
    def normalize(self, match_id: int, team_a: str, team_b: str, bookmaker_rows: list[dict[str, Any]]) -> MarketSnapshot:
        odds_a = [float(row["odds_a"]) for row in bookmaker_rows if row.get("odds_a") and float(row["odds_a"]) > 1.0]
        odds_b = [float(row["odds_b"]) for row in bookmaker_rows if row.get("odds_b") and float(row["odds_b"]) > 1.0]
        if not odds_a or not odds_b:
            return MarketSnapshot(match_id, team_a, team_b, 0, [], None, None, None, None, None, None, None, None, None, None, reliability="unavailable", warnings=["Рынок недоступен. Сравнение с коэффициентами не выполнено."])
        avg_a = sum(odds_a) / len(odds_a)
        avg_b = sum(odds_b) / len(odds_b)
        raw_a = 1 / avg_a
        raw_b = 1 / avg_b
        total = raw_a + raw_b
        return MarketSnapshot(
            match_id=match_id,
            team_a=team_a,
            team_b=team_b,
            bookmaker_count=min(len(odds_a), len(odds_b)),
            bookmakers=[str(row.get("bookmaker", "unknown")) for row in bookmaker_rows],
            odds_a=avg_a,
            odds_b=avg_b,
            best_odds_a=max(odds_a),
            best_odds_b=max(odds_b),
            average_odds_a=avg_a,
            average_odds_b=avg_b,
            implied_probability_a=raw_a,
            implied_probability_b=raw_b,
            no_vig_probability_a=raw_a / total,
            no_vig_probability_b=raw_b / total,
            reliability="medium" if len(odds_a) < 3 else "high",
            warnings=[] if len(odds_a) >= 3 else ["Мало букмекеров для надежной оценки рынка."],
        )


class TheOddsApiClient:
    def __init__(
        self,
        api_key: str,
        *,
        http: HttpJsonClient | None = None,
        base_url: str = "https://api.the-odds-api.com/v4",
        regions: str = "eu,us,uk",
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.regions = regions
        self.http = http or HttpJsonClient(ProviderHttpConfig(timeout_seconds=15, retries=2, backoff_seconds=0.5))
        self.normalizer = MarketNormalizer()

    def dota_sport_key(self) -> str | None:
        sports = self.http.get(f"{self.base_url}/sports/?{urlencode({'apiKey': self.api_key})}")
        if not isinstance(sports, list):
            return None
        for row in sports:
            if not isinstance(row, dict):
                continue
            key = str(row.get("key") or "")
            title = str(row.get("title") or "")
            group = str(row.get("group") or "")
            active = row.get("active", True)
            text = f"{key} {title} {group}".lower()
            if "dota" in text and active is not False:
                return key
        return None

    def fetch_dota_odds(self, sport_key: str | None = None) -> list[dict[str, Any]]:
        sport = sport_key or self.dota_sport_key()
        if not sport:
            return []
        query = urlencode(
            {
                "apiKey": self.api_key,
                "regions": self.regions,
                "markets": "h2h",
                "oddsFormat": "decimal",
                "dateFormat": "unix",
            }
        )
        payload = self.http.get(f"{self.base_url}/sports/{sport}/odds/?{query}")
        return [row for row in payload if isinstance(row, dict)] if isinstance(payload, list) else []

    def snapshot_for_match(self, match_id: int, team_a: str, team_b: str, sport_key: str | None = None) -> MarketSnapshot | None:
        events = self.fetch_dota_odds(sport_key)
        best_event = _best_event(events, team_a, team_b)
        if not best_event:
            return None
        rows = _bookmaker_rows(best_event, team_a, team_b)
        snapshot = self.normalizer.normalize(match_id, team_a, team_b, rows)
        return _with_provider(snapshot, "The Odds API", _event_label(best_event))


class OddinOddsClient:
    """Adapter for an authenticated Oddin-compatible esports odds feed.

    Oddin access is B2B and endpoint names can differ by contract. This client
    intentionally accepts a configured feed URL and normalizes common event/odds
    JSON shapes instead of hardcoding an undocumented public route.
    """

    def __init__(
        self,
        api_key: str,
        feed_url: str,
        *,
        http: HttpJsonClient | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.feed_url = feed_url.strip()
        self.http = http or HttpJsonClient(ProviderHttpConfig(timeout_seconds=15, retries=2, backoff_seconds=0.5))
        self.normalizer = MarketNormalizer()

    def fetch_events(self) -> list[dict[str, Any]]:
        payload = self.http.get(self.feed_url, headers={"Authorization": f"Bearer {self.api_key}"})
        return _extract_event_list(payload)

    def snapshot_for_match(self, match_id: int, team_a: str, team_b: str) -> MarketSnapshot | None:
        events = self.fetch_events()
        best_event = _best_event(events, team_a, team_b)
        if not best_event:
            return None
        rows = _oddin_bookmaker_rows(best_event, team_a, team_b)
        snapshot = self.normalizer.normalize(match_id, team_a, team_b, rows)
        return _with_provider(snapshot, "Oddin.gg", _event_label(best_event))


class PandaScoreClient:
    def __init__(
        self,
        api_key: str,
        *,
        http: HttpJsonClient | None = None,
        base_url: str = "https://api.pandascore.co",
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.http = http or HttpJsonClient(ProviderHttpConfig(timeout_seconds=15, retries=2, backoff_seconds=0.5))

    def fetch_dota_matches(self, state: str = "running", limit: int = 20) -> list[dict[str, Any]]:
        query = urlencode({"page[size]": str(limit)})
        payload = self.http.get(f"{self.base_url}/dota2/matches/{state}?{query}", headers={"Authorization": f"Bearer {self.api_key}"})
        return [row for row in payload if isinstance(row, dict)] if isinstance(payload, list) else []


def _best_event(events: list[dict[str, Any]], team_a: str, team_b: str) -> dict[str, Any] | None:
    target_a = _norm_team(team_a)
    target_b = _norm_team(team_b)
    best: tuple[float, dict[str, Any]] | None = None
    for event in events:
        home, away, teams = _event_team_names(event)
        names = [home, away, *teams]
        score_a = max((_team_score(target_a, _norm_team(name)) for name in names), default=0.0)
        score_b = max((_team_score(target_b, _norm_team(name)) for name in names), default=0.0)
        score = min(score_a, score_b)
        if score < 0.72:
            continue
        if best is None or score > best[0]:
            best = (score, event)
    return best[1] if best else None


def _bookmaker_rows(event: dict[str, Any], team_a: str, team_b: str) -> list[dict[str, Any]]:
    target_a = _norm_team(team_a)
    target_b = _norm_team(team_b)
    rows: list[dict[str, Any]] = []
    for bookmaker in event.get("bookmakers", []) or []:
        if not isinstance(bookmaker, dict):
            continue
        odds_a = None
        odds_b = None
        for market in bookmaker.get("markets", []) or []:
            if not isinstance(market, dict) or market.get("key") != "h2h":
                continue
            for outcome in market.get("outcomes", []) or []:
                if not isinstance(outcome, dict):
                    continue
                name = _norm_team(str(outcome.get("name") or ""))
                price = _float(outcome.get("price"))
                if price is None:
                    continue
                if _team_score(target_a, name) >= 0.72:
                    odds_a = price
                elif _team_score(target_b, name) >= 0.72:
                    odds_b = price
        if odds_a and odds_b:
            rows.append({"bookmaker": bookmaker.get("title") or bookmaker.get("key") or "unknown", "odds_a": odds_a, "odds_b": odds_b})
    return rows


def _oddin_bookmaker_rows(event: dict[str, Any], team_a: str, team_b: str) -> list[dict[str, Any]]:
    target_a = _norm_team(team_a)
    target_b = _norm_team(team_b)
    rows: list[dict[str, Any]] = []
    containers = []
    for key in ("bookmakers", "odds", "markets", "prices"):
        value = event.get(key)
        if isinstance(value, list):
            containers.extend(value)
    if not containers:
        containers = [event]
    for item in containers:
        if not isinstance(item, dict):
            continue
        bookmaker = item.get("bookmaker") or item.get("provider") or item.get("name") or item.get("source") or "Oddin.gg"
        odds_a, odds_b = _paired_odds_from_mapping(item, target_a, target_b)
        if odds_a and odds_b:
            rows.append({"bookmaker": bookmaker, "odds_a": odds_a, "odds_b": odds_b})
            continue
        outcomes = item.get("outcomes") or item.get("selections") or item.get("runners")
        if not isinstance(outcomes, list):
            continue
        found_a = None
        found_b = None
        for outcome in outcomes:
            if not isinstance(outcome, dict):
                continue
            name = _norm_team(str(outcome.get("name") or outcome.get("team") or outcome.get("label") or ""))
            price = _float(outcome.get("price") or outcome.get("odds") or outcome.get("decimal") or outcome.get("value"))
            if price is None:
                continue
            if _team_score(target_a, name) >= 0.72:
                found_a = price
            elif _team_score(target_b, name) >= 0.72:
                found_b = price
        if found_a and found_b:
            rows.append({"bookmaker": bookmaker, "odds_a": found_a, "odds_b": found_b})
    return rows


def _paired_odds_from_mapping(item: dict[str, Any], target_a: str, target_b: str) -> tuple[float | None, float | None]:
    direct_a = _float(item.get("odds_a") or item.get("team_a_odds") or item.get("home_odds") or item.get("home_price"))
    direct_b = _float(item.get("odds_b") or item.get("team_b_odds") or item.get("away_odds") or item.get("away_price"))
    if direct_a and direct_b:
        return direct_a, direct_b
    prices = item.get("prices")
    if isinstance(prices, dict):
        found_a = None
        found_b = None
        for name, value in prices.items():
            normalized = _norm_team(str(name))
            price = _float(value)
            if price is None:
                continue
            if _team_score(target_a, normalized) >= 0.72:
                found_a = price
            elif _team_score(target_b, normalized) >= 0.72:
                found_b = price
        return found_a, found_b
    return None, None


def _extract_event_list(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if not isinstance(payload, dict):
        return []
    for key in ("events", "matches", "data", "items", "results"):
        value = payload.get(key)
        if isinstance(value, list):
            return [row for row in value if isinstance(row, dict)]
    return [payload]


def _event_team_names(event: dict[str, Any]) -> tuple[str, str, list[str]]:
    home = str(event.get("home_team") or event.get("homeTeam") or event.get("home") or "")
    away = str(event.get("away_team") or event.get("awayTeam") or event.get("away") or "")
    teams = [str(item) for item in event.get("teams", []) if item]
    competitors = event.get("competitors") or event.get("participants") or event.get("opponents")
    if isinstance(competitors, list):
        for competitor in competitors:
            if isinstance(competitor, dict):
                name = competitor.get("name") or competitor.get("team_name")
                opponent = competitor.get("opponent")
                if not name and isinstance(opponent, dict):
                    name = opponent.get("name")
                if name:
                    teams.append(str(name))
            elif competitor:
                teams.append(str(competitor))
    return home, away, teams


def _event_label(event: dict[str, Any]) -> str | None:
    home, away, teams = _event_team_names(event)
    if home and away:
        return f"{home} vs {away}"
    if len(teams) >= 2:
        return f"{teams[0]} vs {teams[1]}"
    return str(event.get("name") or event.get("slug") or event.get("id") or "") or None


def _with_provider(snapshot: MarketSnapshot, provider: str, matched_event: str | None) -> MarketSnapshot:
    return MarketSnapshot(**{**snapshot.to_dict(), "provider": provider, "matched_event": matched_event})


def _norm_team(value: str) -> str:
    text = value.lower()
    replacements = {
        "natus vincere": "navi",
        "navi": "navi",
        "team ": "",
        " esports": "",
        " e-sports": "",
        " gaming": "",
        " dota 2": "",
    }
    for before, after in replacements.items():
        text = text.replace(before, after)
    return "".join(ch for ch in text if ch.isalnum())


def _team_score(target: str, candidate: str) -> float:
    if not target or not candidate:
        return 0.0
    if target == candidate:
        return 1.0
    if target in candidate or candidate in target:
        return min(len(target), len(candidate)) / max(len(target), len(candidate))
    overlap = len(set(target) & set(candidate))
    return overlap / max(len(set(target)), len(set(candidate)), 1)


def _float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 1.0 else None
