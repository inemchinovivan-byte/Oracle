from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ..pro_database import NormalizedProMatch


@dataclass(frozen=True)
class HeroDatabaseConfig:
    min_hero_patch_matches: int = 50
    min_hero_role_matches: int = 30
    min_hero_tier_matches: int = 30
    min_hero_recent_matches: int = 30


@dataclass(frozen=True)
class HeroStat:
    hero_id: int
    metric: str
    value: float | None
    sample_size: int
    minimum_required_sample: int
    status: str
    can_use_in_model: bool
    message: str
    last_updated: int = field(default_factory=lambda: int(time.time()))

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class HeroStatBuilder:
    def __init__(self, config: HeroDatabaseConfig | None = None) -> None:
        self.config = config or HeroDatabaseConfig()

    def hero_winrate(self, matches: list[NormalizedProMatch], hero_id: int, *, patch: str | None = None) -> HeroStat:
        rows = [match for match in matches if _hero_in_match(match, hero_id) and (patch is None or match.patch == patch)]
        wins = sum(_hero_won(match, hero_id) for match in rows)
        minimum = self.config.min_hero_patch_matches if patch else self.config.min_hero_recent_matches
        return sufficiency_stat(
            hero_id=hero_id,
            metric="hero_patch_winrate" if patch else "hero_winrate",
            wins=wins,
            games=len(rows),
            minimum=minimum,
            insufficient_message="Недостаточно матчей для надежного вывода по герою на текущем патче.",
        )


def sufficiency_stat(hero_id: int, metric: str, wins: int, games: int, minimum: int, insufficient_message: str) -> HeroStat:
    if games < minimum:
        return HeroStat(
            hero_id=hero_id,
            metric=metric,
            value=None,
            sample_size=games,
            minimum_required_sample=minimum,
            status="insufficient_data" if games else "unusable",
            can_use_in_model=False,
            message=insufficient_message,
        )
    return HeroStat(
        hero_id=hero_id,
        metric=metric,
        value=wins / games,
        sample_size=games,
        minimum_required_sample=minimum,
        status="enough_data",
        can_use_in_model=True,
        message="Данных достаточно для использования в модели.",
    )


def _hero_in_match(match: NormalizedProMatch, hero_id: int) -> bool:
    return any(player.hero_id == hero_id for player in match.players)


def _hero_won(match: NormalizedProMatch, hero_id: int) -> bool:
    for player in match.players:
        if player.hero_id == hero_id and player.team_id:
            return player.team_id == match.winner_team_id
    return False
