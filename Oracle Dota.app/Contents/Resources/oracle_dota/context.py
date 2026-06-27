from __future__ import annotations

from typing import Any

from .features import clamp
from .models import Criterion, PlayerHeroPick


def player_hero_comfort_criterion(
    team_a: list[PlayerHeroPick],
    team_b: list[PlayerHeroPick],
    hero_rows_by_account: dict[int, list[dict[str, Any]]],
) -> Criterion:
    a_score, a_known, a_games = _team_comfort(team_a, hero_rows_by_account)
    b_score, b_known, b_games = _team_comfort(team_b, hero_rows_by_account)
    known = min(a_known, b_known)
    return Criterion(
        key="player_hero_comfort",
        label="Комфорт игроков на героях",
        weight=0.11,
        advantage=clamp((a_score - b_score) / 0.22, -1.0, 1.0),
        team_a_percent=a_score * 100,
        team_b_percent=b_score * 100,
        explanation=(
            "Смотрит, сколько игрок играл на выбранном герое и как часто выигрывал. "
            f"Учтено игроков: {a_known} vs {b_known}; игр на героях: {a_games} vs {b_games}."
        ),
        available=known >= 3,
    )


def roster_stability_criterion(
    current_a: list[PlayerHeroPick],
    current_b: list[PlayerHeroPick],
    recent_a_account_ids: set[int] | dict[int, int],
    recent_b_account_ids: set[int] | dict[int, int],
) -> Criterion:
    a_score, a_retained, a_known, a_core = _roster_stability_score(current_a, recent_a_account_ids)
    b_score, b_retained, b_known, b_core = _roster_stability_score(current_b, recent_b_account_ids)
    return Criterion(
        key="roster_stability",
        label="Стабильность состава",
        weight=0.07,
        advantage=clamp((a_score - b_score) / 0.4, -1.0, 1.0),
        team_a_percent=a_score * 100,
        team_b_percent=b_score * 100,
        explanation=(
            "Сравнивает live-состав с последними картами команды: кто уже играл за команду "
            "и кто появлялся регулярно. "
            f"A: найдено {a_retained}/{a_known}, регулярных {a_core}; "
            f"B: найдено {b_retained}/{b_known}, регулярных {b_core}."
        ),
        available=bool(_current_account_ids(current_a) and _current_account_ids(current_b) and recent_a_account_ids and recent_b_account_ids),
    )


def lane_data_criterion(team_a: list[PlayerHeroPick], team_b: list[PlayerHeroPick]) -> Criterion:
    a_score = _lane_completeness(team_a)
    b_score = _lane_completeness(team_b)
    return Criterion(
        key="lane_data",
        label="Информация по линиям и ролям",
        weight=0.03,
        advantage=clamp((a_score - b_score) / 0.5, -1.0, 1.0),
        team_a_percent=a_score * 100,
        team_b_percent=b_score * 100,
        explanation=(
            "Показывает, отдал ли источник точные роли/линии игроков для этой карты. "
            "В live-матчах эти данные часто появляются позже деталей матча."
        ),
        available=a_score >= 0.8 and b_score >= 0.8,
    )


def market_odds_criterion(odds_a: float | None, odds_b: float | None) -> Criterion:
    if not odds_a or not odds_b or odds_a <= 1.0 or odds_b <= 1.0:
        return Criterion(
            key="market_odds",
            label="Коэффициенты рынка",
            weight=0.09,
            advantage=0.0,
            team_a_percent=50.0,
            team_b_percent=50.0,
            explanation="Коэффициенты не введены, поэтому рынок не влияет на прогноз.",
            available=False,
        )
    raw_a = 1 / odds_a
    raw_b = 1 / odds_b
    total = raw_a + raw_b
    implied_a = raw_a / total
    implied_b = raw_b / total
    return Criterion(
        key="market_odds",
        label="Коэффициенты рынка",
        weight=0.09,
        advantage=clamp((implied_a - implied_b) / 0.28, -1.0, 1.0),
        team_a_percent=implied_a * 100,
        team_b_percent=implied_b * 100,
        explanation=(
            f"Переводит десятичные коэффициенты в вероятность без маржи: "
            f"{odds_a:.2f} vs {odds_b:.2f}."
        ),
        available=True,
    )


def _team_comfort(
    picks: list[PlayerHeroPick],
    hero_rows_by_account: dict[int, list[dict[str, Any]]],
) -> tuple[float, int, int]:
    scores: list[float] = []
    known = 0
    total_games = 0
    for pick in picks:
        row = _hero_row(hero_rows_by_account.get(pick.account_id, []), pick.hero_id)
        if row is None:
            scores.append(0.5)
            continue
        games = int(row.get("games", 0) or 0)
        wins = int(row.get("win", row.get("wins", 0)) or 0)
        if games <= 0:
            scores.append(0.5)
            continue
        known += 1
        total_games += games
        bayes_rate = (wins + 3) / (games + 6)
        confidence = min(games / 20, 1.0)
        scores.append(0.5 + (bayes_rate - 0.5) * confidence)
    if not scores:
        return 0.5, 0, 0
    return sum(scores) / len(scores), known, total_games


def _hero_row(rows: list[dict[str, Any]], hero_id: int) -> dict[str, Any] | None:
    for row in rows:
        if int(row.get("hero_id", 0) or 0) == hero_id:
            return row
    return None


def _roster_stability_score(
    current: list[PlayerHeroPick],
    recent_account_ids: set[int] | dict[int, int],
) -> tuple[float, int, int, int]:
    current_ids = _current_account_ids(current)
    if not current_ids or not recent_account_ids:
        return 0.5, 0, len(current_ids), 0
    appearances = _appearance_counts(recent_account_ids)
    max_seen = max(appearances.values()) if appearances else 1
    retained = len(current_ids & set(appearances))
    retained_rate = retained / len(current_ids)
    frequency = sum(min(appearances.get(account_id, 0) / max_seen, 1.0) for account_id in current_ids) / len(current_ids)
    core_players = sum(1 for account_id in current_ids if appearances.get(account_id, 0) >= max(2, round(max_seen * 0.35)))
    core_rate = core_players / len(current_ids)
    score = clamp(retained_rate * 0.55 + frequency * 0.30 + core_rate * 0.15, 0.0, 1.0)
    return score, retained, len(current_ids), core_players


def _current_account_ids(current: list[PlayerHeroPick]) -> set[int]:
    return {pick.account_id for pick in current if pick.account_id > 0}


def _appearance_counts(recent_account_ids: set[int] | dict[int, int]) -> dict[int, int]:
    if isinstance(recent_account_ids, dict):
        return {account_id: max(0, int(count)) for account_id, count in recent_account_ids.items() if account_id > 0}
    return {account_id: 1 for account_id in recent_account_ids if account_id > 0}


def _lane_completeness(picks: list[PlayerHeroPick]) -> float:
    if not picks:
        return 0.0
    return sum(1 for pick in picks if pick.lane_role > 0) / len(picks)
