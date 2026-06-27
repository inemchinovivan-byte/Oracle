from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .models import PredictionContext

PredictionMode = Literal["pre_draft", "draft_in_progress", "post_draft"]


class PredictionModeRouter:
    def resolve(self, context: PredictionContext) -> PredictionMode:
        if not context.draft_available:
            return "pre_draft"
        if context.draft_available and not context.draft_complete:
            return "draft_in_progress"
        return "post_draft"


@dataclass(frozen=True)
class ModelModeAdjustment:
    use_draft: bool
    confidence_multiplier: float
    warnings: list[str]


class PreDraftModel:
    def adjustment(self) -> ModelModeAdjustment:
        return ModelModeAdjustment(use_draft=False, confidence_multiplier=1.0, warnings=[])


class DraftInProgressModel:
    def adjustment(self) -> ModelModeAdjustment:
        return ModelModeAdjustment(
            use_draft=True,
            confidence_multiplier=0.82,
            warnings=["Драфт ещё не завершён: драфтовые факторы предварительные."],
        )


class PostDraftModel:
    def adjustment(self) -> ModelModeAdjustment:
        return ModelModeAdjustment(use_draft=True, confidence_multiplier=1.0, warnings=[])


def model_for_mode(mode: PredictionMode) -> PreDraftModel | DraftInProgressModel | PostDraftModel:
    if mode == "draft_in_progress":
        return DraftInProgressModel()
    if mode == "post_draft":
        return PostDraftModel()
    return PreDraftModel()
