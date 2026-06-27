from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BacktestWarningReport:
    total_matches: int
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


@dataclass(frozen=True)
class BacktestProfile:
    accuracy: float
    log_loss: float
    brier_score: float
    calibration_error: float
    coverage: float
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


def prediction_time_for_match(match_start_time: int, minutes_before: int = 30) -> int:
    return max(0, match_start_time - minutes_before * 60)


def validate_backtest_sample(total_matches: int) -> BacktestWarningReport:
    warnings = []
    if total_matches < 1_000:
        warnings.append("Выборка недостаточна для надежной оценки качества модели.")
    if total_matches < 10_000:
        warnings.append("База не достигла минимального целевого размера 10 000 матчей. Результаты предварительные.")
    return BacktestWarningReport(total_matches, warnings)
