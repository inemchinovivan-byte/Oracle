from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .ml_model import MLModelResult


@dataclass(frozen=True)
class ModelRouterDecision:
    probability: float
    source: str
    ml_result: MLModelResult

    def to_dict(self) -> dict[str, Any]:
        payload = self.ml_result.to_dict()
        payload["source"] = self.source
        payload["selected_probability"] = self.probability
        return payload


def route_prediction_model(
    heuristic_probability: float,
    features: dict[str, float] | None = None,
    *,
    prediction_mode: str = "pre_draft",
) -> ModelRouterDecision:
    """Эвристический фолбэк, когда обученная модель прогноза не подключена.

    Раньше тут грузилась внешняя logistic-JSON-модель; теперь основной прогноз
    идёт через training_pipeline + StatsEngine, а этот путь оставлен как
    прозрачный эвристический фолбэк.
    """
    return ModelRouterDecision(
        probability=heuristic_probability,
        source="heuristic",
        ml_result=_fallback_result("heuristic-v1", "Обученная модель не подключена; используется эвристика."),
    )


def _fallback_result(version: str, reason: str) -> MLModelResult:
    return MLModelResult(
        raw_probability=None,
        calibrated_probability=None,
        feature_importance={},
        model_version=version,
        training_data_until=None,
        calibration_status="fallback",
        used_ml=False,
        fallback_reason=reason,
    )
