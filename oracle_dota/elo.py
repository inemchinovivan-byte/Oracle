from __future__ import annotations

from dataclasses import dataclass
from math import pow

from .features import clamp
from .models import Criterion, MatchRecord, TeamProfile


BASE_RATING = 1500.0
K_FACTOR = 32.0


@dataclass(frozen=True)
class EloSnapshot:
    ratings: dict[int, float]
    rated_matches: int

    def rating_for(self, team_id: int) -> float:
        return self.ratings.get(team_id, BASE_RATING)


def team_strength_criterion(team_a: TeamProfile, team_b: TeamProfile) -> Criterion:
    snapshot = build_elo_snapshot([team_a, team_b])
    rating_a = snapshot.rating_for(team_a.team_id)
    rating_b = snapshot.rating_for(team_b.team_id)
    expected_a = expected_score(rating_a, rating_b)

    available = snapshot.rated_matches >= 5
    return Criterion(
        key="team_strength",
        label="Сила команды / Elo",
        weight=0.18,
        advantage=clamp((expected_a - 0.5) / 0.25, -1.0, 1.0),
        team_a_percent=expected_a * 100,
        team_b_percent=(1 - expected_a) * 100,
        explanation=(
            f"Elo рассчитан по {snapshot.rated_matches} известным картам в хронологическом порядке; "
            f"рейтинг {team_a.name}: {rating_a:.0f}, {team_b.name}: {rating_b:.0f}."
        ),
        available=available,
    )


def build_elo_snapshot(profiles: list[TeamProfile]) -> EloSnapshot:
    ratings: dict[int, float] = {}
    seen_match_ids: set[int] = set()
    rated_matches = 0

    for match in _chronological_unique_matches(profiles):
        if match.opposing_team_id is None:
            continue
        if match.match_id > 0 and match.match_id in seen_match_ids:
            continue
        if match.match_id > 0:
            seen_match_ids.add(match.match_id)
        _update_ratings(ratings, match)
        rated_matches += 1

    return EloSnapshot(ratings=ratings, rated_matches=rated_matches)


def expected_score(rating_a: float, rating_b: float) -> float:
    return 1 / (1 + pow(10, (rating_b - rating_a) / 400))


def _chronological_unique_matches(profiles: list[TeamProfile]) -> list[MatchRecord]:
    matches = [match for profile in profiles for match in profile.matches]
    return sorted(matches, key=lambda match: (match.start_time or 0, match.match_id))


def _update_ratings(ratings: dict[int, float], match: MatchRecord) -> None:
    assert match.opposing_team_id is not None
    team_rating = ratings.get(match.team_id, BASE_RATING)
    opponent_rating = ratings.get(match.opposing_team_id, BASE_RATING)
    expected_team = expected_score(team_rating, opponent_rating)
    actual_team = 1.0 if match.won else 0.0

    ratings[match.team_id] = team_rating + K_FACTOR * (actual_team - expected_team)
    ratings[match.opposing_team_id] = opponent_rating + K_FACTOR * ((1 - actual_team) - (1 - expected_team))
