from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..pro_database import NormalizedProMatch


@dataclass(frozen=True)
class PlayerHeroComfortStat:
    account_id: int
    hero_id: int
    role: str | None
    games: int
    winrate: float | None
    comfort_score: float | None
    sample_size: int
    minimum_required_sample: int
    status: str
    can_use_in_model: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class PlayerComfortCalculator:
    def __init__(self, min_player_hero_matches: int = 5, min_player_hero_role_matches: int = 3) -> None:
        self.min_player_hero_matches = min_player_hero_matches
        self.min_player_hero_role_matches = min_player_hero_role_matches

    def calculate(self, matches: list[NormalizedProMatch], account_id: int, hero_id: int, role: str | None = None) -> PlayerHeroComfortStat:
        rows = [
            (match, player)
            for match in matches
            for player in match.players
            if player.account_id == account_id and player.hero_id == hero_id and (role is None or player.role == role)
        ]
        minimum = self.min_player_hero_role_matches if role else self.min_player_hero_matches
        if len(rows) < minimum:
            return PlayerHeroComfortStat(account_id, hero_id, role, len(rows), None, None, len(rows), minimum, "insufficient_data" if rows else "unusable", False, "Недостаточно данных по игроку на этом герое.")
        wins = sum(player.team_id == match.winner_team_id for match, player in rows)
        winrate = wins / len(rows)
        return PlayerHeroComfortStat(account_id, hero_id, role, len(rows), winrate, winrate, len(rows), minimum, "enough_data", True, "Данных достаточно.")
