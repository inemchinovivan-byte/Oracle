from __future__ import annotations

from math import exp, log
from typing import Any


def platt_scale(probability: float, a: float = 1.0, b: float = 0.0) -> float:
    logit = log(max(0.001, min(0.999, probability)) / max(0.001, min(0.999, 1 - probability)))
    return 1 / (1 + exp(-(a * logit + b)))


def brier_score(probabilities: list[float], labels: list[bool]) -> float:
    if not probabilities:
        return 0.0
    return sum((p - float(y)) ** 2 for p, y in zip(probabilities, labels)) / len(probabilities)


def expected_calibration_error(probabilities: list[float], labels: list[bool], buckets: int = 10) -> float:
    if not probabilities:
        return 0.0
    total = len(probabilities)
    error = 0.0
    for bucket in range(buckets):
        low = bucket / buckets
        high = (bucket + 1) / buckets
        rows = [(p, y) for p, y in zip(probabilities, labels) if low <= p < high or (bucket == buckets - 1 and p == 1.0)]
        if not rows:
            continue
        avg_p = sum(p for p, _ in rows) / len(rows)
        avg_y = sum(float(y) for _, y in rows) / len(rows)
        error += len(rows) / total * abs(avg_p - avg_y)
    return error


def reliability_diagram_data(probabilities: list[float], labels: list[bool], buckets: int = 10) -> list[dict[str, Any]]:
    rows = []
    for bucket in range(buckets):
        low = bucket / buckets
        high = (bucket + 1) / buckets
        subset = [(p, y) for p, y in zip(probabilities, labels) if low <= p < high or (bucket == buckets - 1 and p == 1.0)]
        rows.append(
            {
                "bucket": f"{low:.1f}-{high:.1f}",
                "count": len(subset),
                "avg_probability": sum(p for p, _ in subset) / len(subset) if subset else 0.0,
                "actual_rate": sum(float(y) for _, y in subset) / len(subset) if subset else 0.0,
            }
        )
    return rows
