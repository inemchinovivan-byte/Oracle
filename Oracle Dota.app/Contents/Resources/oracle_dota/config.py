from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import Criterion


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelConfig:
    weights: dict[str, float]
    label: str = "custom"

    @classmethod
    def default(cls) -> "ModelConfig":
        return cls(weights={}, label="default")

    def apply(self, criteria: list[Criterion]) -> list[Criterion]:
        if not self.weights:
            return criteria
        return [
            Criterion(
                key=criterion.key,
                label=criterion.label,
                weight=self.weights.get(criterion.key, criterion.weight),
                advantage=criterion.advantage,
                team_a_percent=criterion.team_a_percent,
                team_b_percent=criterion.team_b_percent,
                explanation=criterion.explanation,
                available=criterion.available,
            )
            for criterion in criteria
        ]


def load_model_config(path: str | None) -> ModelConfig:
    if not path:
        return ModelConfig.default()
    payload = _load_json(path)
    if not isinstance(payload, dict):
        raise ConfigError("config root must be a JSON object")
    weights = payload.get("weights", {})
    if not isinstance(weights, dict):
        raise ConfigError("config weights must be a JSON object")
    parsed_weights = _parse_weights(weights)
    label = str(payload.get("label") or Path(path).stem)
    return ModelConfig(weights=parsed_weights, label=label)


def load_model_configs(paths: list[str] | None) -> list[ModelConfig]:
    if not paths:
        return [ModelConfig.default()]
    return [load_model_config(path) for path in paths]


def _load_json(path: str) -> Any:
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as exc:
        raise ConfigError(f"could not read config {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in config {path}: {exc}") from exc


def _parse_weights(raw: dict) -> dict[str, float]:
    weights: dict[str, float] = {}
    for key, value in raw.items():
        try:
            weight = float(value)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"weight for {key!r} must be numeric") from exc
        if weight < 0:
            raise ConfigError(f"weight for {key!r} must be non-negative")
        weights[str(key)] = weight
    return weights
