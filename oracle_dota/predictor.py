from __future__ import annotations

from dataclasses import dataclass
from math import exp
from typing import Any

from .config import ModelConfig
from .data_quality import evaluate_data_quality
from .draft_analysis import build_draft_breakdown
from .draft import draft_criteria
from .elo import team_strength_criterion
from .features import (
    closing_speed_criterion,
    experience_criterion,
    head_to_head_criterion,
    recent_form_criterion,
    side_criterion,
    momentum_criterion,
)
from .draft import HERO_BY_KEY, normalize_hero_name
from .hero_stats import HeroStatsDataset
from .leakage import LeakageReport, combine_leakage_reports, filter_matches_before_target
from .ml_model import MLModelResult
from .model_router import ModelRouterDecision, route_prediction_model
from .modes import PredictionModeRouter, model_for_mode
from .models import Criterion, PlayerHeroPick, Prediction, PredictionContext, TeamProfile


@dataclass(frozen=True)
class PredictionInput:
    team_a: TeamProfile
    team_b: TeamProfile
    side_a: str = "unknown"
    draft_a: list[str] | None = None
    draft_b: list[str] | None = None
    draft_a_ids: list[int] | None = None
    draft_b_ids: list[int] | None = None
    use_elo: bool = True
    config: ModelConfig = ModelConfig.default()
    hero_stats: HeroStatsDataset | None = None
    extra_criteria: list[Criterion] | None = None
    context: PredictionContext | None = None
    team_a_picks: list[PlayerHeroPick] | None = None
    team_b_picks: list[PlayerHeroPick] | None = None
    stats_engine: Any = None
    forecast_model: dict[str, Any] | None = None


def predict_match(input_data: PredictionInput) -> Prediction:
    context = input_data.context or _context_from_input(input_data)
    team_a, team_b, leakage_report = _filtered_profiles(input_data.team_a, input_data.team_b, context)
    prediction_mode = PredictionModeRouter().resolve(context)
    mode_adjustment = model_for_mode(prediction_mode).adjustment()
    criteria = [
        recent_form_criterion(team_a, team_b),
        momentum_criterion(team_a, team_b),
        side_criterion(team_a, team_b, input_data.side_a),
        experience_criterion(team_a, team_b),
        closing_speed_criterion(team_a, team_b),
        head_to_head_criterion(team_a, team_b),
    ]
    if input_data.use_elo:
        criteria.insert(0, team_strength_criterion(team_a, team_b))
    draft_notes: list[str] = []
    if mode_adjustment.use_draft:
        draft_items, draft_notes = draft_criteria(
            input_data.draft_a or [],
            input_data.draft_b or [],
            input_data.hero_stats,
            input_data.draft_a_ids,
            input_data.draft_b_ids,
        )
        criteria.extend(draft_items)
    if input_data.extra_criteria:
        criteria.extend(input_data.extra_criteria)
    criteria = input_data.config.apply(criteria)

    raw_score = sum(criterion.contribution for criterion in criteria)
    heuristic_probability_a = _score_to_probability(raw_score)
    # Обученная модель (Elo+форма+винрейты) — основной прогноз, если подключена;
    # эвристические критерии остаются как объяснение вклада факторов.
    forecast_probability_a = _forecast_model_probability(input_data)
    data_confidence = _data_confidence(team_a, team_b, criteria) * mode_adjustment.confidence_multiplier
    data_confidence = max(0.10, min(1.0, data_confidence))
    if forecast_probability_a is not None:
        # Модель уже откалибрована температурой — не прогоняем через старый ML-роутер
        # и НЕ сжимаем повторно к 50%, иначе портим калибровку.
        model_probability_a = forecast_probability_a
        ml_decision = _forecast_model_decision(input_data.forecast_model, forecast_probability_a)
        probability_a = forecast_probability_a
    else:
        model_probability_a = heuristic_probability_a
        ml_decision = route_prediction_model(model_probability_a, prediction_mode=prediction_mode)
        probability_a = _shrink_to_neutral(ml_decision.probability, data_confidence)
    probability_b = 1 - probability_a
    data_quality = evaluate_data_quality(
        team_a=team_a,
        team_b=team_b,
        context=context,
        criteria=criteria,
        leakage_report=leakage_report,
        hero_stats_available=input_data.hero_stats is not None,
        prediction_mode=prediction_mode,
    )
    data_quality_payload = data_quality.to_dict()
    data_quality_payload.update(
        {
            "team_a_matches_used": len(team_a.matches),
            "team_b_matches_used": len(team_b.matches),
            "target_start_time_known": context.target_start_time is not None,
            "patch": context.patch,
            "lineups_known": context.lineups_known,
            "draft_available": context.draft_available,
            "draft_complete": context.draft_complete,
        }
    )
    technical_warnings = [
        *mode_adjustment.warnings,
        *leakage_report.history_warnings,
        "Вероятности heuristic-модели не прошли полноценную калибровку.",
    ]
    draft_breakdown = None
    if (input_data.draft_a or input_data.draft_b) and mode_adjustment.use_draft:
        draft_breakdown = build_draft_breakdown(
            team_a_heroes=input_data.draft_a or [],
            team_b_heroes=input_data.draft_b or [],
            side_a=input_data.side_a,
            team_a_picks=input_data.team_a_picks,
            team_b_picks=input_data.team_b_picks,
            pre_draft_probability=model_probability_a,
            player_comfort_criterion=_criterion_by_key(criteria, "player_hero_comfort"),
            roster_criterion=_criterion_by_key(criteria, "roster_stability"),
        )

    return Prediction(
        team_a_name=team_a.name,
        team_b_name=team_b.name,
        team_a_probability=probability_a,
        team_b_probability=probability_b,
        confidence=_confidence_label(data_confidence, probability_a),
        criteria=criteria,
        notes=_notes(team_a, team_b, criteria, draft_notes),
        model_probability=model_probability_a,
        prediction_mode=prediction_mode,
        data_quality=data_quality_payload,
        technical_warnings=technical_warnings,
        leakage_report=leakage_report.to_dict(),
        draft_breakdown=draft_breakdown,
        ml_result=ml_decision.to_dict(),
    )


def _forecast_model_probability(input_data: PredictionInput) -> float | None:
    """Вероятность победы team_a по обученной модели (Elo+форма+винрейты).

    Возвращает None, если модель/движок статистики не подключены — тогда
    предсказатель остаётся на эвристике. team_a трактуется как Radiant
    (для side_a='radiant' это точно; иначе — приближение, как и раньше).
    """
    engine = input_data.stats_engine
    model = input_data.forecast_model
    if engine is None or not model:
        return None
    radiant_ids = _hero_ids_for(input_data.draft_a_ids, input_data.draft_a)
    dire_ids = _hero_ids_for(input_data.draft_b_ids, input_data.draft_b)
    radiant_pairs = _pairs_from_picks(input_data.team_a_picks)
    dire_pairs = _pairs_from_picks(input_data.team_b_picks)
    features = engine.features_for(
        input_data.team_a.team_id,
        input_data.team_b.team_id,
        radiant_ids,
        dire_ids,
        radiant_pairs,
        dire_pairs,
    )
    return engine.predict_radiant(model, features)


def _forecast_model_decision(model: dict[str, Any] | None, probability: float) -> ModelRouterDecision:
    """Отразить в ml_result, что использовалась обученная калиброванная модель."""
    model = model or {}
    result = MLModelResult(
        raw_probability=probability,
        calibrated_probability=probability,
        feature_importance={str(k): float(v) for k, v in (model.get("feature_importance") or {}).items()},
        model_version=str(model.get("model_version") or "oracle-forecast"),
        training_data_until=None,
        calibration_status="calibrated",
        used_ml=True,
    )
    return ModelRouterDecision(probability=probability, source="forecast_model", ml_result=result)


def _pairs_from_picks(picks: list[PlayerHeroPick] | None) -> list[tuple[int, int]]:
    if not picks:
        return []
    return [(pick.account_id, pick.hero_id) for pick in picks if pick.account_id and pick.hero_id]


def _hero_ids_for(ids: list[int] | None, names: list[str] | None) -> list[int]:
    if ids:
        return [hero_id for hero_id in ids if hero_id]
    resolved: list[int] = []
    for name in names or []:
        hero = HERO_BY_KEY.get(normalize_hero_name(name))
        if hero:
            resolved.append(hero.hero_id)
    return resolved


def _context_from_input(input_data: PredictionInput) -> PredictionContext:
    draft_a_len = len(input_data.draft_a or [])
    draft_b_len = len(input_data.draft_b or [])
    draft_available = draft_a_len > 0 or draft_b_len > 0
    return PredictionContext(
        team_a_id=input_data.team_a.team_id,
        team_b_id=input_data.team_b.team_id,
        side_assignment_known=input_data.side_a != "unknown",
        draft_available=draft_available,
        draft_complete=draft_a_len >= 5 and draft_b_len >= 5,
        market_odds_available=bool(input_data.extra_criteria and any(c.key == "market_odds" and c.available for c in input_data.extra_criteria)),
    )


def _filtered_profiles(
    team_a: TeamProfile,
    team_b: TeamProfile,
    context: PredictionContext,
) -> tuple[TeamProfile, TeamProfile, LeakageReport]:
    filtered_a, report_a = filter_matches_before_target(
        team_a.matches,
        target_match_id=context.target_match_id,
        target_start_time=context.target_start_time,
        prediction_timestamp=context.prediction_timestamp,
    )
    filtered_b, report_b = filter_matches_before_target(
        team_b.matches,
        target_match_id=context.target_match_id,
        target_start_time=context.target_start_time,
        prediction_timestamp=context.prediction_timestamp,
    )
    return (
        TeamProfile(team_id=team_a.team_id, name=team_a.name, matches=filtered_a),
        TeamProfile(team_id=team_b.team_id, name=team_b.name, matches=filtered_b),
        combine_leakage_reports([report_a, report_b]),
    )


def _criterion_by_key(criteria: list[Criterion], key: str) -> Criterion | None:
    for criterion in criteria:
        if criterion.key == key:
            return criterion
    return None


def _score_to_probability(score: float) -> float:
    return 1 / (1 + exp(-2.4 * score))


def _shrink_to_neutral(probability: float, confidence: float) -> float:
    return 0.5 + (probability - 0.5) * confidence


def _data_confidence(
    team_a: TeamProfile,
    team_b: TeamProfile,
    criteria: list[Criterion],
) -> float:
    sample_score = min(len(team_a.matches), len(team_b.matches), 50) / 50
    available_weight = sum(criterion.weight for criterion in criteria if criterion.available)
    total_weight = sum(criterion.weight for criterion in criteria)
    feature_score = available_weight / total_weight if total_weight else 0.0
    return max(0.25, min(1.0, 0.65 * sample_score + 0.35 * feature_score))


def _confidence_label(confidence: float, probability_a: float) -> str:
    distance = abs(probability_a - 0.5)
    if confidence < 0.45:
        return "низкая: мало или неполные данные"
    if distance < 0.035:
        return "низкая: команды выглядят очень близко"
    if confidence > 0.75 and distance > 0.08:
        return "высокая"
    return "средняя"


def _notes(
    team_a: TeamProfile,
    team_b: TeamProfile,
    criteria: list[Criterion],
    draft_notes: list[str],
) -> list[str]:
    notes: list[str] = []
    if len(team_a.matches) < 20 or len(team_b.matches) < 20:
        notes.append("Свежая выборка небольшая, поэтому вероятность специально подтянута ближе к 50%.")
    if not any(criterion.key == "side" and criterion.available for criterion in criteria):
        notes.append("Сторона карты неизвестна, преимущество Radiant/Dire считается нейтральным.")
    if not any(criterion.key == "head_to_head" and criterion.available for criterion in criteria):
        notes.append("В свежей истории не найдено заметного преимущества по очным встречам.")
    notes.extend(draft_notes)
    if not any(criterion.key.startswith("draft_") for criterion in criteria):
        notes.append("Драфт не указан: синергия героев, матчапы и контрпики считаются нейтральными.")
    if not any(criterion.key == "team_strength" for criterion in criteria):
        notes.append("Критерий силы команды по Elo отключён для этого расчёта.")
    if not any(criterion.key == "player_hero_comfort" for criterion in criteria):
        notes.append("Комфорт игроков на героях не учтён: нет данных по игрокам и героям.")
    if not any(criterion.key == "roster_stability" for criterion in criteria):
        notes.append("Стабильность состава не учтена: не удалось сравнить текущий состав с недавними картами.")
    if not any(criterion.key == "market_odds" and criterion.available for criterion in criteria):
        notes.append("Коэффициенты рынка не учтены: введи десятичные коэффициенты, если хочешь добавить рыночную оценку.")
    notes.append("Точные линии учитываются, когда OpenDota отдаёт роли игроков; замены состава оцениваются через стабильность текущей пятёрки.")
    return notes
