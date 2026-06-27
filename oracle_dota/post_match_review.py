from __future__ import annotations

from typing import Any


def review_prediction_after_match(
    prediction_snapshot: dict[str, Any],
    actual_result: dict[str, Any],
    match_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    team_a = str(prediction_snapshot.get("team_a") or "Team A")
    team_b = str(prediction_snapshot.get("team_b") or "Team B")
    probability_a = float(prediction_snapshot.get("team_a_probability") or 0.5)
    actual_team_a_won = bool(actual_result.get("team_a_won", actual_result.get("radiant_win", False)))
    predicted_team_a = probability_a >= 0.5
    correct = predicted_team_a == actual_team_a_won
    confidence = str(prediction_snapshot.get("confidence") or "")
    criteria = list(prediction_snapshot.get("criteria") or [])
    worked, missed = _factor_review(criteria, predicted_team_a, actual_team_a_won)
    data_quality = prediction_snapshot.get("data_quality") or {}
    draft = prediction_snapshot.get("draft_breakdown") or {}
    external = (prediction_snapshot.get("ai_analysis") or {}).get("external_context_summary", "")
    timeline = _timeline_diagnosis(prediction_snapshot, actual_result, match_details or {}, predicted_team_a, actual_team_a_won)
    learning = _learning_signal(prediction_snapshot, correct, missed, data_quality, draft, timeline)
    return {
        "correct": correct,
        "predicted_winner": team_a if predicted_team_a else team_b,
        "actual_winner": team_a if actual_team_a_won else team_b,
        "probability_was_justified": _probability_justified(probability_a, correct),
        "confidence_was_justified": _confidence_justified(confidence, correct, probability_a),
        "factors_that_worked": worked,
        "factors_that_failed": missed,
        "data_problem": _data_problem_text(data_quality),
        "draft_evaluation_problem": _draft_problem_text(draft, correct),
        "external_context_problem": _external_problem_text(external),
        "timeline_diagnosis": timeline,
        "learning_signal": learning,
        "can_improve_future_forecasts": learning["can_improve_future_forecasts"],
        "model_improvements": _model_improvements(prediction_snapshot, correct),
        "features_to_revisit": _features_to_revisit(missed, data_quality, draft),
        "snapshot_used": True,
        "match_details_seen": bool(match_details),
    }


def _factor_review(criteria: list[Any], predicted_team_a: bool, actual_team_a_won: bool) -> tuple[list[str], list[str]]:
    worked: list[str] = []
    missed: list[str] = []
    for row in criteria:
        if not isinstance(row, dict) or not row.get("available", True):
            continue
        advantage = float(row.get("advantage") or 0.0)
        if abs(advantage) < 0.03:
            continue
        favored_team_a = advantage > 0
        label = str(row.get("label") or row.get("key") or "Фактор")
        if favored_team_a == actual_team_a_won:
            worked.append(label)
        elif favored_team_a == predicted_team_a:
            missed.append(label)
    return worked[:8], missed[:8]


def _probability_justified(probability_a: float, correct: bool) -> str:
    favorite_prob = max(probability_a, 1 - probability_a)
    if correct and favorite_prob >= 0.57:
        return "да, фаворит подтвердил перевес"
    if correct:
        return "частично, прогноз был близким"
    if favorite_prob >= 0.62:
        return "нет, модель переоценила фаворита"
    return "нет, но матч был близким по вероятности"


def _confidence_justified(confidence: str, correct: bool, probability_a: float) -> str:
    if "выс" in confidence and not correct:
        return "нет: высокая уверенность не подтвердилась"
    if "низ" in confidence and not correct:
        return "да: прогноз заранее был отмечен как рискованный"
    if correct:
        return "скорее да"
    return "частично"


def _data_problem_text(data_quality: dict[str, Any]) -> str:
    score = float(data_quality.get("score", 0) or 0)
    if score < 55:
        return "возможна: качество данных было низким или средним"
    missing = data_quality.get("missing_data") or []
    if missing:
        return "частичная: были недостающие данные"
    return "явной проблемы качества данных не видно"


def _draft_problem_text(draft: dict[str, Any], correct: bool) -> str:
    if not draft:
        return "драфт не был сохранен в snapshot"
    warnings = draft.get("draft_warnings") or []
    if not correct and warnings:
        return "возможна: в драфте были предупреждения, которые могли оказаться важнее модели"
    return "явной драфтовой проблемы по snapshot не видно"


def _external_problem_text(summary: str) -> str:
    if not summary or "не найден" in summary:
        return "внешний контекст не был подтвержден источниками"
    return "внешний контекст был сохранен в snapshot"


def _model_improvements(snapshot: dict[str, Any], correct: bool) -> list[str]:
    items = ["Добавить больше матчей в backtest по текущему патчу."]
    if not correct:
        items.append("Проверить калибровку вероятностей в бакетах фаворитов.")
        items.append("Сравнить ошибку с baseline рынка и Elo.")
    if not snapshot.get("ml_result", {}).get("used_ml"):
        items.append("Обучить ML-модель на time-split датасете и оставить heuristic fallback.")
    return items


def _features_to_revisit(missed: list[str], data_quality: dict[str, Any], draft: dict[str, Any]) -> list[str]:
    result = list(missed[:5])
    if float(data_quality.get("score", 0) or 0) < 60:
        result.append("Data Quality Score")
    if draft and draft.get("draft_warnings"):
        result.append("Драфтовые предупреждения")
    return result or ["Критичных признаков для пересмотра не выделено"]


def _timeline_diagnosis(
    snapshot: dict[str, Any],
    actual_result: dict[str, Any],
    details: dict[str, Any],
    predicted_team_a: bool,
    actual_team_a_won: bool,
) -> dict[str, Any]:
    team_a = str(snapshot.get("team_a") or "Team A")
    team_b = str(snapshot.get("team_b") or "Team B")
    team_a_side = str(snapshot.get("team_a_side") or actual_result.get("team_a_side") or "").lower()
    if not team_a_side:
        context = snapshot.get("prediction_context") or {}
        team_a_id = _safe_int(context.get("team_a_id"))
        radiant_team_id = _safe_int(context.get("radiant_team_id"))
        dire_team_id = _safe_int(context.get("dire_team_id"))
        if team_a_id and radiant_team_id and team_a_id == radiant_team_id:
            team_a_side = "radiant"
        elif team_a_id and dire_team_id and team_a_id == dire_team_id:
            team_a_side = "dire"

    gold = _number_series(details.get("radiant_gold_adv"))
    xp = _number_series(details.get("radiant_xp_adv"))
    turning_points = _turning_points_from_advantage(gold, team_a_side, predicted_team_a, actual_team_a_won)
    objective_notes = _objective_notes(details, team_a_side)
    fight_notes = _teamfight_notes(details, team_a_side)
    available = {
        "gold_advantage": bool(gold),
        "xp_advantage": bool(xp),
        "objectives": bool(objective_notes),
        "teamfights": bool(fight_notes),
        "team_a_side_known": team_a_side in {"radiant", "dire"},
    }
    missing = [label for key, label in {
        "gold_advantage": "график преимущества по золоту",
        "xp_advantage": "график преимущества по опыту",
        "objectives": "объекты/Roshan/башни",
        "teamfights": "командные драки",
        "team_a_side_known": "точная сторона Team A",
    }.items() if not available[key]]
    predicted = team_a if predicted_team_a else team_b
    actual = team_a if actual_team_a_won else team_b
    diagnosis = _timeline_summary(predicted, actual, turning_points, objective_notes, fight_notes, missing)
    return {
        "available": available,
        "missing": missing,
        "team_a_side": team_a_side or "unknown",
        "predicted_team": predicted,
        "actual_team": actual,
        "turning_points": turning_points,
        "objective_notes": objective_notes[:5],
        "teamfight_notes": fight_notes[:5],
        "summary": diagnosis,
    }


def _turning_points_from_advantage(
    radiant_gold_adv: list[float],
    team_a_side: str,
    predicted_team_a: bool,
    actual_team_a_won: bool,
) -> list[dict[str, Any]]:
    if len(radiant_gold_adv) < 6 or team_a_side not in {"radiant", "dire"}:
        return []
    sign = 1.0 if team_a_side == "radiant" else -1.0
    team_a_adv = [value * sign for value in radiant_gold_adv]
    predicted_sign = 1.0 if predicted_team_a else -1.0
    actual_sign = 1.0 if actual_team_a_won else -1.0
    windows: list[dict[str, Any]] = []
    for start in range(0, max(0, len(team_a_adv) - 5)):
        end = start + 5
        delta = team_a_adv[end] - team_a_adv[start]
        move_against_prediction = -delta * predicted_sign
        if move_against_prediction < 1500:
            continue
        windows.append(
            {
                "minute": end,
                "from_minute": start,
                "to_minute": end,
                "gold_swing": round(delta, 1),
                "before_gold_advantage_team_a": round(team_a_adv[start], 1),
                "after_gold_advantage_team_a": round(team_a_adv[end], 1),
                "interpretation": _swing_text(end, delta, predicted_team_a),
                "severity": _swing_severity(move_against_prediction),
            }
        )
    windows.sort(key=lambda row: ({"high": 3, "medium": 2, "low": 1}[row["severity"]], abs(row["gold_swing"])), reverse=True)
    if not windows:
        final_adv = team_a_adv[-1]
        if final_adv * actual_sign > 2500:
            return [{
                "minute": len(team_a_adv) - 1,
                "from_minute": max(0, len(team_a_adv) - 6),
                "to_minute": len(team_a_adv) - 1,
                "gold_swing": round(team_a_adv[-1] - team_a_adv[max(0, len(team_a_adv) - 6)], 1),
                "before_gold_advantage_team_a": round(team_a_adv[max(0, len(team_a_adv) - 6)], 1),
                "after_gold_advantage_team_a": round(final_adv, 1),
                "interpretation": "Финальный график преимущества лучше объясняет победителя, чем исходный pre-match прогноз.",
                "severity": "medium",
            }]
    return windows[:4]


def _objective_notes(details: dict[str, Any], team_a_side: str) -> list[dict[str, Any]]:
    rows = details.get("objectives")
    if not isinstance(rows, list):
        return []
    notes: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        subtype = str(row.get("subtype") or row.get("type") or "").lower()
        if not any(token in subtype for token in ("roshan", "aegis", "barracks", "tower")):
            continue
        minute = max(0, _safe_int(row.get("time")) // 60)
        side = _objective_side(row, team_a_side)
        notes.append({
            "minute": minute,
            "event": subtype or "objective",
            "side": side,
            "interpretation": f"{minute} мин: {side} получил(а) важный объект ({subtype or 'objective'}).",
        })
    notes.sort(key=lambda item: item["minute"], reverse=True)
    return notes


def _teamfight_notes(details: dict[str, Any], team_a_side: str) -> list[dict[str, Any]]:
    fights = details.get("teamfights")
    if not isinstance(fights, list):
        return []
    notes: list[dict[str, Any]] = []
    for fight in fights:
        if not isinstance(fight, dict):
            continue
        players = fight.get("players")
        if not isinstance(players, list):
            continue
        radiant_deaths = 0
        dire_deaths = 0
        for player in players:
            if not isinstance(player, dict):
                continue
            deaths = _safe_int(player.get("deaths"))
            if deaths <= 0:
                continue
            slot = _safe_int(player.get("player_slot"))
            if slot < 128:
                radiant_deaths += deaths
            else:
                dire_deaths += deaths
        diff = radiant_deaths - dire_deaths
        if abs(diff) < 2:
            continue
        minute = max(0, _safe_int(fight.get("start")) // 60)
        hurt_side = "radiant" if diff > 0 else "dire"
        if team_a_side == "dire":
            hurt_label = "Team A" if hurt_side == "dire" else "Team B"
        elif team_a_side == "radiant":
            hurt_label = "Team A" if hurt_side == "radiant" else "Team B"
        else:
            hurt_label = hurt_side
        notes.append({
            "minute": minute,
            "radiant_deaths": radiant_deaths,
            "dire_deaths": dire_deaths,
            "hurt_side": hurt_label,
            "interpretation": f"{minute} мин: крупная драка против {hurt_label}, смерти {radiant_deaths}:{dire_deaths}.",
        })
    notes.sort(key=lambda item: (item["minute"], abs(item["radiant_deaths"] - item["dire_deaths"])), reverse=True)
    return notes


def _learning_signal(
    snapshot: dict[str, Any],
    correct: bool,
    missed: list[str],
    data_quality: dict[str, Any],
    draft: dict[str, Any],
    timeline: dict[str, Any],
) -> dict[str, Any]:
    probability_a = float(snapshot.get("team_a_probability") or 0.5)
    favorite_probability = max(probability_a, 1 - probability_a)
    if correct:
        signal = "validated"
        can_improve = "да, как подтверждение калибровки в этом диапазоне вероятности"
        actions = ["Сохранить как успешный snapshot для калибровки вероятностного бакета."]
    elif favorite_probability >= 0.65 and missed:
        signal = "strong_recalibration_candidate"
        can_improve = "да, если похожие ошибки повторяются в backtest/live-журнале"
        actions = ["Понизить доверие к ошибочным факторам только после серии похожих матчей.", "Проверить калибровку бакета 65%+ против реальных исходов."]
    elif timeline.get("turning_points"):
        signal = "live_feature_candidate"
        can_improve = "да, для live-прогнозов: такие события надо учитывать как признаки состояния карты"
        actions = ["Добавить live-признаки: gold/xp swing, Roshan, tower/barracks, крупные драки.", "Не переносить этот вывод напрямую в pre-match модель."]
    elif (data_quality and float(data_quality.get("score", 0) or 0) < 60) or (timeline["missing"] and not timeline.get("turning_points")):
        signal = "data_gap"
        can_improve = "да, но сначала через исправление сбора данных, а не через изменение весов"
        actions = ["Не переобучать веса по этому матчу, пока не закрыты недостающие данные.", "Добавить недостающие live/objective/teamfight признаки в сбор."]
    elif draft and draft.get("draft_warnings"):
        signal = "draft_review_candidate"
        can_improve = "возможно, если такие драфтовые предупреждения часто совпадают с ошибками"
        actions = ["Собрать статистику по каждому draft warning и проверить на time-split backtest."]
    else:
        signal = "variance"
        can_improve = "слабо: одиночный близкий проигрыш не должен менять модель"
        actions = ["Сохранить матч в журнал ошибок, но не менять веса по одному кейсу."]
    return {
        "signal": signal,
        "can_improve_future_forecasts": can_improve,
        "recommended_actions": actions,
        "factors_to_track": _unique([*missed, *timeline.get("missing", [])])[:8],
    }


def _timeline_summary(
    predicted: str,
    actual: str,
    turning_points: list[dict[str, Any]],
    objectives: list[dict[str, Any]],
    fights: list[dict[str, Any]],
    missing: list[str],
) -> str:
    if turning_points:
        first = turning_points[0]
        return (
            f"Прогноз был за {predicted}, но победил {actual}. "
            f"Главный найденный перелом: {first['from_minute']}-{first['to_minute']} мин, "
            f"изменение золота Team A {first['gold_swing']:+.0f}. "
            "Это полезный сигнал для live-модели, но для pre-match весов нужен повторяемый паттерн."
        )
    if objectives or fights:
        return f"Прогноз был за {predicted}, победил {actual}. Есть события карты, но явный gold-swing не найден."
    if missing:
        return f"Прогноз был за {predicted}, победил {actual}. Причина не доказана: не хватает {', '.join(missing[:3])}."
    return f"Прогноз был за {predicted}, победил {actual}. Явного перелома в доступных деталях не найдено."


def _swing_text(minute: int, delta: float, predicted_team_a: bool) -> str:
    direction = "Team A" if delta > 0 else "Team B"
    predicted = "Team A" if predicted_team_a else "Team B"
    return f"{minute} мин: преимущество резко ушло к {direction}; это движение против исходного прогноза за {predicted}."


def _swing_severity(value: float) -> str:
    if value >= 7000:
        return "high"
    if value >= 3500:
        return "medium"
    return "low"


def _objective_side(row: dict[str, Any], team_a_side: str) -> str:
    team = _safe_int(row.get("team"))
    if team in {2, 3}:
        side = "radiant" if team == 2 else "dire"
    else:
        key = str(row.get("key") or "").lower()
        side = "radiant" if "radiant" in key else "dire" if "dire" in key else "unknown"
    if team_a_side == "radiant" and side in {"radiant", "dire"}:
        return "Team A" if side == "radiant" else "Team B"
    if team_a_side == "dire" and side in {"radiant", "dire"}:
        return "Team A" if side == "dire" else "Team B"
    return side


def _number_series(value: Any) -> list[float]:
    if not isinstance(value, list):
        return []
    result: list[float] = []
    for item in value:
        try:
            result.append(float(item))
        except (TypeError, ValueError):
            continue
    return result


def _safe_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        text = str(item or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result
