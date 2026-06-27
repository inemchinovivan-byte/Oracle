from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MLModelResult:
    raw_probability: float | None
    calibrated_probability: float | None
    feature_importance: dict[str, float]
    model_version: str
    training_data_until: int | None
    calibration_status: str
    used_ml: bool
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_probability": self.raw_probability,
            "calibrated_probability": self.calibrated_probability,
            "feature_importance": self.feature_importance,
            "model_version": self.model_version,
            "training_data_until": self.training_data_until,
            "calibration_status": self.calibration_status,
            "used_ml": self.used_ml,
            "fallback_reason": self.fallback_reason,
        }
