from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelRegistryEntry:
    model_id: str
    model_type: str
    model_version: str
    training_data_range: str
    number_of_matches: int
    feature_set_version: str
    calibration_version: str | None
    training_date: int
    backtest_report_path: str
    status: str
    metrics: dict[str, float]
    missing_data_policy: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class ModelComparator:
    def __init__(self, log_loss_threshold: float = 0.005) -> None:
        self.log_loss_threshold = log_loss_threshold

    def decide(self, current: ModelRegistryEntry, candidate: ModelRegistryEntry) -> str:
        improvement = current.metrics.get("log_loss", 1) - candidate.metrics.get("log_loss", 1)
        if improvement < 0:
            return "rejected"
        if candidate.metrics.get("coverage", 0) < current.metrics.get("coverage", 0):
            return "rejected"
        if candidate.metrics.get("calibration_error", 1) > current.metrics.get("calibration_error", 1):
            return "needs_manual_review"
        if candidate.metrics.get("brier_score", 1) > current.metrics.get("brier_score", 1):
            return "needs_manual_review"
        if improvement >= self.log_loss_threshold and not candidate.metrics.get("overconfident", 0):
            return "approved"
        return "needs_manual_review"


class ModelRegistry:
    def __init__(self, path: str | Path = "data/model_registry.json") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> list[ModelRegistryEntry]:
        if not self.path.exists():
            return []
        return [ModelRegistryEntry(**row) for row in json.loads(self.path.read_text(encoding="utf-8"))]

    def save(self, entries: list[ModelRegistryEntry]) -> None:
        self.path.write_text(json.dumps([entry.to_dict() for entry in entries], ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, entry: ModelRegistryEntry) -> None:
        entries = [row for row in self.load() if row.model_id != entry.model_id]
        entries.append(entry)
        self.save(entries)

    def production(self) -> ModelRegistryEntry | None:
        for entry in self.load():
            if entry.status == "production":
                return entry
        return None


class ProductionModelManager:
    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    def promote(self, candidate: ModelRegistryEntry) -> bool:
        if candidate.status != "approved":
            return False
        entries = [
            ModelRegistryEntry(**{**entry.to_dict(), "status": "archived" if entry.status == "production" else entry.status})
            for entry in self.registry.load()
        ]
        entries = [entry for entry in entries if entry.model_id != candidate.model_id]
        entries.append(ModelRegistryEntry(**{**candidate.to_dict(), "status": "production"}))
        self.registry.save(entries)
        return True


def candidate_entry(model_id: str, metrics: dict[str, float], number_of_matches: int) -> ModelRegistryEntry:
    return ModelRegistryEntry(
        model_id=model_id,
        model_type="candidate",
        model_version=model_id,
        training_data_range="time_split",
        number_of_matches=number_of_matches,
        feature_set_version="feature-set-v1",
        calibration_version=None,
        training_date=int(time.time()),
        backtest_report_path="",
        status="candidate",
        metrics=metrics,
        missing_data_policy="no_mean_imputation",
        notes=[],
    )
