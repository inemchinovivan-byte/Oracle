from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ..pro_database import NormalizedProMatch


@dataclass(frozen=True)
class HeroSynergyStat:
    hero_ids: tuple[int, ...]
    matches_together: int
    winrate: float | None
    synergy_lift: float | None
    sample_size: int
    minimum_required_sample: int
    status: str
    can_use_in_model: bool
    message: str
    last_updated: int = field(default_factory=lambda: int(time.time()))

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class SynergyCalculator:
    def __init__(self, min_pair_matches: int = 30, min_trio_matches: int = 50) -> None:
        self.min_pair_matches = min_pair_matches
        self.min_trio_matches = min_trio_matches

    def pair_synergy(self, matches: list[NormalizedProMatch], hero_a: int, hero_b: int) -> HeroSynergyStat:
        return self._synergy(matches, (hero_a, hero_b), self.min_pair_matches)

    def trio_synergy(self, matches: list[NormalizedProMatch], hero_ids: tuple[int, int, int]) -> HeroSynergyStat:
        return self._synergy(matches, hero_ids, self.min_trio_matches)

    def _synergy(self, matches: list[NormalizedProMatch], hero_ids: tuple[int, ...], minimum: int) -> HeroSynergyStat:
        rows = [match for match in matches if _same_team(match, hero_ids)]
        wins = sum(_team_with_heroes_won(match, hero_ids) for match in rows)
        if len(rows) < minimum:
            return HeroSynergyStat(
                hero_ids=hero_ids,
                matches_together=len(rows),
                winrate=None,
                synergy_lift=None,
                sample_size=len(rows),
                minimum_required_sample=minimum,
                status="insufficient_data" if rows else "unusable",
                can_use_in_model=False,
                message="Недостаточно профессиональных матчей для надежной оценки синергии. Фактор исключен из расчета.",
            )
        winrate = wins / len(rows)
        return HeroSynergyStat(hero_ids, len(rows), winrate, winrate - 0.5, len(rows), minimum, "enough_data", True, "Данных достаточно.")


def _same_team(match: NormalizedProMatch, hero_ids: tuple[int, ...]) -> bool:
    by_team: dict[int, set[int]] = {}
    for player in match.players:
        if player.team_id and player.hero_id:
            by_team.setdefault(player.team_id, set()).add(player.hero_id)
    wanted = set(hero_ids)
    return any(wanted <= heroes for heroes in by_team.values())


def _team_with_heroes_won(match: NormalizedProMatch, hero_ids: tuple[int, ...]) -> bool:
    wanted = set(hero_ids)
    for team_id in {player.team_id for player in match.players if player.team_id}:
        heroes = {player.hero_id for player in match.players if player.team_id == team_id}
        if wanted <= heroes:
            return team_id == match.winner_team_id
    return False
