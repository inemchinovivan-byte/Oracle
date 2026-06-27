from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EnsemblePrediction:
    final_probability_a: float
    final_probability_b: float
    raw_model_probability: float | None
    calibrated_model_probability: float | None
    market_probability: float | None
    heuristic_probability: float | None
    confidence: str
    uncertainty_level: str
    weights_used: dict[str, float]
    warnings: list[str]
    missing_data_report: list[dict[str, Any]]
    excluded_features: list[str]
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class EnsembleModel:
    def combine(
        self,
        *,
        heuristic_probability: float | None,
        ml_probability: float | None,
        calibrated_probability: float | None,
        market_probability: float | None,
        data_quality_score: int,
        missing_data_report: list[dict[str, Any]] | None = None,
        excluded_features: list[str] | None = None,
    ) -> EnsemblePrediction:
        weights: dict[str, float] = {}
        warnings: list[str] = []
        missing = missing_data_report or []
        excluded = excluded_features or []
        numerator = 0.0
        denominator = 0.0
        if market_probability is not None:
            weights["market"] = 0.35
            numerator += market_probability * weights["market"]
            denominator += weights["market"]
        else:
            warnings.append("Рынок недоступен; market baseline не заменяется на 50/50.")
            excluded.append("market_probability")
        if calibrated_probability is not None:
            weights["calibrated_ml"] = 0.40
            numerator += calibrated_probability * weights["calibrated_ml"]
            denominator += weights["calibrated_ml"]
        elif ml_probability is not None:
            weights["raw_ml"] = 0.25
            numerator += ml_probability * weights["raw_ml"]
            denominator += weights["raw_ml"]
            warnings.append("ML вероятность не прошла калибровку.")
        if heuristic_probability is not None:
            weights["heuristic"] = 0.25
            numerator += heuristic_probability * weights["heuristic"]
            denominator += weights["heuristic"]
        if denominator == 0:
            final = 0.5
            warnings.append("Нет доступных компонентов ensemble; показана нейтральная техническая вероятность.")
        else:
            final = numerator / denominator
        confidence = "низкая" if data_quality_score < 60 or any(item.get("severity") == "critical" for item in missing) else "средняя" if data_quality_score < 80 else "высокая"
        return EnsemblePrediction(
            final_probability_a=final,
            final_probability_b=1 - final,
            raw_model_probability=ml_probability,
            calibrated_model_probability=calibrated_probability,
            market_probability=market_probability,
            heuristic_probability=heuristic_probability,
            confidence=confidence,
            uncertainty_level="high" if confidence == "низкая" else "medium" if confidence == "средняя" else "low",
            weights_used=weights,
            warnings=warnings,
            missing_data_report=missing,
            excluded_features=sorted(set(excluded)),
            explanation="Ensemble использует только доступные компоненты и явно показывает исключенные признаки.",
        )
