from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from .leakage import LeakageReport
from .models import Criterion, PredictionContext, TeamProfile

DataQualityLevel = Literal["high", "medium", "low", "critical"]


@dataclass(frozen=True)
class DataQualityResult:
    score: int
    level: DataQualityLevel
    warnings: list[str]
    blocking_issues: list[str]
    missing_data: list[str]
    recommendations: list[str]

    def to_dict(self) -> dict[str, object]:
        return {
            "score": self.score,
            "level": self.level,
            "warnings": self.warnings,
            "blocking_issues": self.blocking_issues,
            "missing_data": self.missing_data,
            "recommendations": self.recommendations,
        }


@dataclass(frozen=True)
class MissingDataItem:
    missing_field: str
    affected_module: str
    severity: str
    why_it_matters: str
    required_source: str
    suggested_fix: str
    can_prediction_continue: bool
    should_exclude_feature: bool

    def to_dict(self) -> dict[str, object]:
        return self.__dict__


@dataclass(frozen=True)
class DataQualityReport:
    data_quality_score: int
    source_coverage: dict[str, object]
    completeness: dict[str, object]
    freshness: dict[str, object]
    roster_confidence: dict[str, object]
    draft_confidence: dict[str, object]
    patch_relevance: dict[str, object]
    market_quality: dict[str, object]
    missing_data_report: list[MissingDataItem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "data_quality_score": self.data_quality_score,
            "source_coverage": self.source_coverage,
            "completeness": self.completeness,
            "freshness": self.freshness,
            "roster_confidence": self.roster_confidence,
            "draft_confidence": self.draft_confidence,
            "patch_relevance": self.patch_relevance,
            "market_quality": self.market_quality,
            "missing_data_report": [item.to_dict() for item in self.missing_data_report],
            "warnings": self.warnings,
        }


def build_data_quality_report(
    *,
    score: int,
    connected_sources: list[str] | None = None,
    not_configured_sources: list[str] | None = None,
    source_errors: dict[str, str] | None = None,
    source_conflicts: list[str] | None = None,
    completeness: dict[str, bool] | None = None,
    freshness: dict[str, object] | None = None,
    roster_confidence: dict[str, object] | None = None,
    draft_confidence: dict[str, object] | None = None,
    patch_relevance: dict[str, object] | None = None,
    market_quality: dict[str, object] | None = None,
    missing_items: list[MissingDataItem] | None = None,
) -> DataQualityReport:
    missing = list(missing_items or [])
    warnings = []
    if not_configured_sources:
        warnings.append("Часть источников не настроена; отсутствующие данные не подставляются средними значениями.")
    if any(item.should_exclude_feature for item in missing):
        warnings.append("Часть признаков исключена из модели из-за нехватки данных.")
    return DataQualityReport(
        data_quality_score=max(0, min(100, score)),
        source_coverage={
            "connected_sources": connected_sources or [],
            "not_configured_sources": not_configured_sources or [],
            "source_errors": source_errors or {},
            "source_conflicts": source_conflicts or [],
        },
        completeness=completeness or {},
        freshness=freshness or {},
        roster_confidence=roster_confidence or {},
        draft_confidence=draft_confidence or {},
        patch_relevance=patch_relevance or {},
        market_quality=market_quality or {},
        missing_data_report=missing,
        warnings=warnings,
    )


def missing_data_item(
    missing_field: str,
    affected_module: str,
    severity: str,
    why_it_matters: str,
    required_source: str,
    suggested_fix: str,
    *,
    can_prediction_continue: bool = True,
    should_exclude_feature: bool = True,
) -> MissingDataItem:
    return MissingDataItem(
        missing_field=missing_field,
        affected_module=affected_module,
        severity=severity,
        why_it_matters=why_it_matters,
        required_source=required_source,
        suggested_fix=suggested_fix,
        can_prediction_continue=can_prediction_continue,
        should_exclude_feature=should_exclude_feature,
    )


def evaluate_data_quality(
    team_a: TeamProfile,
    team_b: TeamProfile,
    context: PredictionContext,
    criteria: list[Criterion],
    leakage_report: LeakageReport | None,
    hero_stats_available: bool,
    prediction_mode: str,
) -> DataQualityResult:
    score = 100
    warnings: list[str] = []
    blocking: list[str] = []
    missing: list[str] = []
    recommendations: list[str] = []

    min_matches = min(len(team_a.matches), len(team_b.matches))
    if min_matches < 5:
        score -= 30
        blocking.append("У одной из команд меньше 5 релевантных карт.")
    elif min_matches < 10:
        score -= 16
        warnings.append("У одной из команд меньше 10 релевантных карт.")

    if context.target_start_time is None:
        score -= 10
        warnings.append("Неизвестно время старта прогнозируемого матча, проверка будущих матчей неполная.")
        recommendations.append("Передавай target_start_time для честной отсечки истории.")

    if leakage_report is None or not leakage_report.leakage_check_passed:
        score -= 25
        blocking.append("Проверка на утечку данных не прошла полностью.")
    else:
        if leakage_report.excluded_future_matches_count:
            warnings.append(f"Из истории исключены будущие карты: {leakage_report.excluded_future_matches_count}.")
        if leakage_report.matches_without_start_time_count:
            score -= 7
            warnings.append(f"Есть матчи без start_time: {leakage_report.matches_without_start_time_count}.")

    if prediction_mode == "post_draft" and not context.draft_complete:
        score -= 25
        blocking.append("Режим post_draft требует полный драфт, но драфт неполный.")
    elif prediction_mode == "draft_in_progress":
        score -= 12
        warnings.append("Драфт ещё не завершён, драфтовая часть прогноза нестабильна.")
    elif not context.draft_available:
        score -= 7
        missing.append("Драфт отсутствует.")

    if not context.lineups_known:
        score -= 8
        missing.append("Составы игроков неизвестны.")

    if not hero_stats_available:
        score -= 6
        missing.append("Нет отдельной базы hero stats.")

    if not context.side_assignment_known:
        score -= 5
        missing.append("Стороны Radiant/Dire не подтверждены.")

    if not _criterion_available(criteria, "head_to_head"):
        score -= 4
        missing.append("Нет свежих очных встреч.")

    if not _criterion_available(criteria, "market_odds"):
        score -= 3
        missing.append("Коэффициенты рынка не введены.")

    if context.patch is None:
        score -= 6
        warnings.append("Патч не указан, нельзя проверить актуальность меты.")
    else:
        recommendations.append(f"Проверить, что история относится к патчу {context.patch}.")

    fresh = _freshness_score(team_a, team_b, context)
    if fresh < 0.4:
        score -= 10
        warnings.append("История команд выглядит устаревшей.")
    elif fresh < 0.7:
        score -= 5
        warnings.append("Свежесть истории средняя.")

    score = max(0, min(100, score))
    level: DataQualityLevel
    if blocking and score < 45:
        level = "critical"
    elif score >= 80:
        level = "high"
    elif score >= 60:
        level = "medium"
    elif score >= 35:
        level = "low"
    else:
        level = "critical"

    if score < 70:
        recommendations.append("Использовать прогноз как ориентир, а не как сильный сигнал.")
    if not context.market_odds_available:
        recommendations.append("Добавить коэффициенты рынка для сравнения с внешней оценкой.")

    return DataQualityResult(
        score=score,
        level=level,
        warnings=warnings,
        blocking_issues=blocking,
        missing_data=missing,
        recommendations=recommendations,
    )


def _criterion_available(criteria: list[Criterion], key: str) -> bool:
    return any(criterion.key == key and criterion.available for criterion in criteria)


def _freshness_score(team_a: TeamProfile, team_b: TeamProfile, context: PredictionContext) -> float:
    reference = context.prediction_timestamp or context.target_start_time or int(time.time())
    latest_times = [
        max((match.start_time for match in team.matches if match.start_time > 0), default=0)
        for team in (team_a, team_b)
    ]
    if not all(latest_times):
        return 0.5
    max_age_days = max((reference - latest) / 86_400 for latest in latest_times)
    if max_age_days <= 14:
        return 1.0
    if max_age_days <= 45:
        return 0.7
    if max_age_days <= 90:
        return 0.4
    return 0.2
