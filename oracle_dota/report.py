from __future__ import annotations

from .backtest import BacktestComparison, BacktestResult, BacktestSweep
from .models import Criterion, Prediction


def format_prediction(prediction: Prediction) -> str:
    lines = [
        f"{prediction.team_a_name} vs {prediction.team_b_name}",
        "",
        "Прогноз:",
        f"- {prediction.team_a_name}: {_pct(prediction.team_a_probability)}",
        f"- {prediction.team_b_name}: {_pct(prediction.team_b_probability)}",
        f"- Уверенность: {prediction.confidence}",
        "",
        "Критерии:",
    ]

    for criterion in sorted(
        prediction.criteria,
        key=lambda item: abs(item.contribution),
        reverse=True,
    ):
        lines.append(_format_criterion(prediction, criterion))

    lines.extend(["", "Заметки:"])
    lines.extend(f"- {note}" for note in prediction.notes)
    return "\n".join(lines)


def format_backtest(result: BacktestResult) -> str:
    lines = [
        f"Backtest: {result.team_a_name} vs {result.team_b_name}",
        "",
        f"- Evaluated maps: {result.total}",
        f"- Skipped maps: {result.skipped}",
        f"- Accuracy: {_pct(result.accuracy)}",
        f"- Brier score: {result.brier_score:.4f}",
        f"- Log loss: {result.log_loss:.4f}",
        f"- Average predicted {result.team_a_name}: {_pct(result.average_probability)}",
        f"- Actual {result.team_a_name} win rate: {_pct(result.actual_team_a_win_rate)}",
    ]

    if not result.cases:
        lines.extend(
            [
                "",
                "No testable maps found. Try a larger --limit or lower --min-history.",
            ]
        )
        return "\n".join(lines)

    lines.extend(["", "Recent evaluated cases:"])
    for case in result.cases[-10:]:
        team_a_name = case.team_a_name or result.team_a_name
        team_b_name = case.team_b_name or result.team_b_name
        outcome = team_a_name if case.team_a_won else team_b_name
        mark = "OK" if case.correct else "MISS"
        lines.append(
            f"- match {case.match_id}: {team_a_name} vs {team_b_name}; predicted {team_a_name} "
            f"{_pct(case.team_a_probability)}, winner {outcome}, {mark}; "
            f"history {case.team_a_history}/{case.team_b_history}"
        )
    return "\n".join(lines)


def format_backtest_comparison(comparison: BacktestComparison) -> str:
    baseline = comparison.baseline
    challenger = comparison.challenger
    return "\n".join(
        [
            f"Backtest comparison: {comparison.challenger_label} vs {comparison.baseline_label}",
            "",
            f"- Evaluated maps: {challenger.total}",
            f"- Skipped maps: {challenger.skipped}",
            f"- Accuracy: {_pct(baseline.accuracy)} -> {_pct(challenger.accuracy)} ({comparison.accuracy_delta:+.3f})",
            f"- Brier score: {baseline.brier_score:.4f} -> {challenger.brier_score:.4f} ({comparison.brier_delta:+.4f})",
            f"- Log loss: {baseline.log_loss:.4f} -> {challenger.log_loss:.4f} ({comparison.log_loss_delta:+.4f})",
            "",
            "Lower Brier/log loss is better; higher accuracy is better.",
        ]
    )


def format_backtest_sweep(sweep: BacktestSweep) -> str:
    lines = ["Weight sweep:", ""]
    for index, (label, result) in enumerate(sweep.ranked, start=1):
        lines.append(
            f"{index}. {label}: maps {result.total}, skipped {result.skipped}, "
            f"accuracy {_pct(result.accuracy)}, Brier {result.brier_score:.4f}, "
            f"log loss {result.log_loss:.4f}"
        )
    if not sweep.results:
        lines.append("No configs were evaluated.")
    return "\n".join(lines)


def _format_criterion(prediction: Prediction, criterion: Criterion) -> str:
    leader = prediction.team_a_name if criterion.advantage > 0 else prediction.team_b_name
    if not criterion.available or abs(criterion.advantage) < 0.03:
        leader = "нейтрально"
    availability = "" if criterion.available else " (мало данных)"
    return (
        f"- {criterion.label}{availability}: "
        f"{prediction.team_a_name} {_pct01(criterion.team_a_percent)} vs "
        f"{prediction.team_b_name} {_pct01(criterion.team_b_percent)}; "
        f"преимущество: {leader}; вклад {criterion.contribution:+.3f}. "
        f"{criterion.explanation}"
    )


def _pct(probability: float) -> str:
    return f"{probability * 100:.1f}%"


def _pct01(percent: float) -> str:
    return f"{percent:.1f}%"
