from __future__ import annotations

from statistics import mean

from .models import Criterion, MatchRecord, TeamProfile


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def safe_rate(wins: int, total: int, neutral: float = 0.5) -> float:
    if total <= 0:
        return neutral
    return wins / total


def weighted_win_rate(matches: list[MatchRecord], decay: float = 0.94) -> float:
    if not matches:
        return 0.5

    weighted_wins = 0.0
    total_weight = 0.0
    for index, match in enumerate(matches):
        weight = decay**index
        weighted_wins += weight if match.won else 0.0
        total_weight += weight
    return weighted_wins / total_weight


def recent_form_criterion(team_a: TeamProfile, team_b: TeamProfile) -> Criterion:
    a_rate = weighted_win_rate(team_a.matches)
    b_rate = weighted_win_rate(team_b.matches)
    advantage = clamp((a_rate - b_rate) / 0.35, -1.0, 1.0)
    return Criterion(
        key="recent_form",
        label="Текущая форма",
        weight=0.30,
        advantage=advantage,
        team_a_percent=a_rate * 100,
        team_b_percent=b_rate * 100,
        explanation="Винрейт с повышенным весом последних карт: свежие игры важнее старых.",
    )


def momentum_criterion(team_a: TeamProfile, team_b: TeamProfile) -> Criterion:
    def momentum(matches: list[MatchRecord]) -> float:
        if len(matches) < 6:
            return 0.0
        recent = safe_rate(sum(match.won for match in matches[:5]), min(5, len(matches[:5])))
        previous_slice = matches[5:10]
        previous = safe_rate(sum(match.won for match in previous_slice), len(previous_slice))
        return recent - previous

    a_momentum = momentum(team_a.matches)
    b_momentum = momentum(team_b.matches)
    advantage = clamp((a_momentum - b_momentum) / 0.6, -1.0, 1.0)
    return Criterion(
        key="momentum",
        label="Краткосрочный импульс",
        weight=0.12,
        advantage=advantage,
        team_a_percent=(0.5 + a_momentum / 2) * 100,
        team_b_percent=(0.5 + b_momentum / 2) * 100,
        explanation="Сравнивает последние 5 карт с предыдущими 5: команда ускоряется или проседает.",
    )


def side_criterion(team_a: TeamProfile, team_b: TeamProfile, side_a: str) -> Criterion:
    if side_a == "unknown":
        return Criterion(
            key="side",
            label="Сторона карты",
            weight=0.08,
            advantage=0.0,
            team_a_percent=50.0,
            team_b_percent=50.0,
            explanation="Сторона карты неизвестна, поэтому этот фактор не влияет на прогноз.",
            available=False,
        )

    side_b = "dire" if side_a == "radiant" else "radiant"
    a_rate = _side_win_rate(team_a.matches, side_a)
    b_rate = _side_win_rate(team_b.matches, side_b)
    advantage = clamp((a_rate - b_rate) / 0.4, -1.0, 1.0)
    return Criterion(
        key="side",
        label="Сторона карты",
        weight=0.08,
        advantage=advantage,
        team_a_percent=a_rate * 100,
        team_b_percent=b_rate * 100,
        explanation=f"Team A играет за {_side_ru(side_a)}, Team B за {_side_ru(side_b)}.",
    )


def experience_criterion(team_a: TeamProfile, team_b: TeamProfile) -> Criterion:
    a_count = len(team_a.matches)
    b_count = len(team_b.matches)
    a_score = clamp(a_count / 50, 0.0, 1.0)
    b_score = clamp(b_count / 50, 0.0, 1.0)
    advantage = clamp((a_score - b_score) / 0.5, -1.0, 1.0)
    return Criterion(
        key="experience",
        label="Информация по сбору данных",
        weight=0.06,
        advantage=advantage,
        team_a_percent=a_score * 100,
        team_b_percent=b_score * 100,
        explanation=(
            f"Собрано карт: {team_a.name} — {a_count}, {team_b.name} — {b_count}. "
            "Чем больше свежих карт, тем устойчивее прогноз."
        ),
    )


def closing_speed_criterion(team_a: TeamProfile, team_b: TeamProfile) -> Criterion:
    a_score = _closing_speed_score(team_a.matches)
    b_score = _closing_speed_score(team_b.matches)
    advantage = clamp((a_score - b_score) / 0.4, -1.0, 1.0)
    return Criterion(
        key="closing_speed",
        label="Скорость закрытия карт",
        weight=0.10,
        advantage=advantage,
        team_a_percent=a_score * 100,
        team_b_percent=b_score * 100,
        explanation="Учитывает, как быстро команда выигрывает и насколько быстро проигрывает.",
    )


def head_to_head_criterion(team_a: TeamProfile, team_b: TeamProfile) -> Criterion:
    h2h = [match for match in team_a.matches if match.opposing_team_id == team_b.team_id]
    total = len(h2h)
    if total == 0:
        return Criterion(
            key="head_to_head",
            label="Очные встречи",
            weight=0.10,
            advantage=0.0,
            team_a_percent=50.0,
            team_b_percent=50.0,
            explanation="В свежей истории Team A не найдено очных карт против Team B.",
            available=False,
        )

    a_rate = safe_rate(sum(match.won for match in h2h), total)
    advantage = clamp((a_rate - 0.5) / 0.4, -1.0, 1.0)
    confidence_multiplier = clamp(total / 5, 0.2, 1.0)
    return Criterion(
        key="head_to_head",
        label="Очные встречи",
        weight=0.10 * confidence_multiplier,
        advantage=advantage,
        team_a_percent=a_rate * 100,
        team_b_percent=(1 - a_rate) * 100,
        explanation=f"Основано на {total} недавних очных карт(ах).",
    )


def _side_win_rate(matches: list[MatchRecord], side: str) -> float:
    wanted_radiant = side == "radiant"
    side_matches = [match for match in matches if match.radiant == wanted_radiant]
    return safe_rate(sum(match.won for match in side_matches), len(side_matches))


def _side_ru(side: str) -> str:
    return {"radiant": "Radiant", "dire": "Dire"}.get(side, side)


def _closing_speed_score(matches: list[MatchRecord]) -> float:
    wins = [match.duration_seconds for match in matches if match.won and match.duration_seconds > 0]
    losses = [match.duration_seconds for match in matches if not match.won and match.duration_seconds > 0]
    if not wins and not losses:
        return 0.5

    win_score = 0.5
    loss_score = 0.5
    if wins:
        avg_win = mean(wins)
        win_score = clamp((3000 - avg_win) / 1800, 0.0, 1.0)
    if losses:
        avg_loss = mean(losses)
        loss_score = clamp((avg_loss - 1800) / 1800, 0.0, 1.0)
    return (win_score + loss_score) / 2
