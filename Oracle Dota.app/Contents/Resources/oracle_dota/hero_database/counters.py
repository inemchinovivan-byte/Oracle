from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..pro_database import NormalizedProMatch


@dataclass(frozen=True)
class CounterStat:
    hero_a: int
    hero_b: int
    matches: int
    winrate_a_vs_b: float | None
    counter_lift: float | None
    minimum_required_sample: int
    status: str
    can_use_in_model: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


@dataclass(frozen=True)
class LaneMatchupStat:
    lane_type: str
    matches: int
    lane_win_proxy: float | None
    gold_advantage_at_10: float | None
    xp_advantage_at_10: float | None
    minimum_required_sample: int
    status: str
    can_use_in_model: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class CounterCalculator:
    def __init__(self, min_counter_matches: int = 30, min_lane_matchup_matches: int = 25) -> None:
        self.min_counter_matches = min_counter_matches
        self.min_lane_matchup_matches = min_lane_matchup_matches

    def counter(self, matches: list[NormalizedProMatch], hero_a: int, hero_b: int) -> CounterStat:
        rows = [match for match in matches if _opposed(match, hero_a, hero_b)]
        wins = sum(_hero_a_won(match, hero_a) for match in rows)
        if len(rows) < self.min_counter_matches:
            return CounterStat(hero_a, hero_b, len(rows), None, None, self.min_counter_matches, "insufficient_data" if rows else "unusable", False, "Недостаточно матчей для надежной оценки контрпика. Фактор исключен.")
        winrate = wins / len(rows)
        return CounterStat(hero_a, hero_b, len(rows), winrate, winrate - 0.5, self.min_counter_matches, "enough_data", True, "Данных достаточно.")

    def lane_matchup(self, roles_confirmed: bool, matches: int, lane_win_proxy: float | None = None) -> LaneMatchupStat:
        if not roles_confirmed:
            return LaneMatchupStat("unknown", 0, None, None, None, self.min_lane_matchup_matches, "unusable", False, "Lane matchup не используется: роли или линии не подтверждены.")
        if matches < self.min_lane_matchup_matches:
            return LaneMatchupStat("confirmed_roles", matches, None, None, None, self.min_lane_matchup_matches, "insufficient_data", False, "Недостаточно lane-matchup матчей для надежного вывода.")
        return LaneMatchupStat("confirmed_roles", matches, lane_win_proxy, None, None, self.min_lane_matchup_matches, "enough_data", True, "Данных достаточно.")


def _opposed(match: NormalizedProMatch, hero_a: int, hero_b: int) -> bool:
    team_a = _hero_team(match, hero_a)
    team_b = _hero_team(match, hero_b)
    return bool(team_a and team_b and team_a != team_b)


def _hero_team(match: NormalizedProMatch, hero_id: int) -> int | None:
    for player in match.players:
        if player.hero_id == hero_id:
            return player.team_id
    return None


def _hero_a_won(match: NormalizedProMatch, hero_a: int) -> bool:
    return _hero_team(match, hero_a) == match.winner_team_id
