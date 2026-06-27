from __future__ import annotations

import copy
import json
import time
from typing import Any


SECRET_KEYS = {"api_key", "AI_API_KEY", "authorization", "Authorization"}


def sanitize_for_export(payload: Any) -> Any:
    if isinstance(payload, dict):
        clean: dict[str, Any] = {}
        for key, value in payload.items():
            if key in SECRET_KEYS or "api_key" in key.lower():
                clean[key] = "***"
            else:
                clean[key] = sanitize_for_export(value)
        return clean
    if isinstance(payload, list):
        return [sanitize_for_export(item) for item in payload]
    return payload


def export_prediction_json(prediction: dict[str, Any]) -> str:
    payload = sanitize_for_export(copy.deepcopy(prediction))
    payload["exported_at"] = int(time.time())
    return json.dumps(payload, ensure_ascii=False, indent=2)


def export_prediction_markdown(prediction: dict[str, Any]) -> str:
    payload = sanitize_for_export(copy.deepcopy(prediction))
    team_a = payload.get("team_a", "Team A")
    team_b = payload.get("team_b", "Team B")
    draft = payload.get("draft_breakdown") or {}
    data_quality = payload.get("data_quality") or {}
    ai = payload.get("ai_analysis") or {}
    risks = ai.get("forecast_risks") or {}
    lines = [
        f"# Oracle Dota Report: {team_a} vs {team_b}",
        "",
        f"- Generated at: {int(time.time())}",
        f"- Prediction mode: {payload.get('prediction_mode', 'unknown')}",
        f"- {team_a}: {_pct(payload.get('team_a_probability'))}",
        f"- {team_b}: {_pct(payload.get('team_b_probability'))}",
        f"- Confidence: {payload.get('confidence', 'unknown')}",
        f"- Data Quality: {data_quality.get('score', 'n/a')}/100 ({data_quality.get('level', 'unknown')})",
        f"- Model version: {(payload.get('ml_result') or {}).get('model_version', 'heuristic-v1')}",
        "",
        "Вероятность модели, не гарантия результата.",
        "",
        "## Pre-draft vs Post-draft",
        f"- Pre-draft: {_pct(draft.get('pre_draft_probability'))}",
        f"- Post-draft: {_pct(draft.get('post_draft_probability'))}",
        f"- Delta: {_pp(draft.get('draft_probability_delta'))}",
        f"- Reasons: {'; '.join(draft.get('main_reasons_for_delta') or []) or 'нет данных'}",
        "",
        "## Draft",
        f"- Lines: {draft.get('lane_breakdown', 'нет данных')}",
        f"- Synergy: {draft.get('synergy_breakdown', 'нет данных')}",
        f"- Counters: {draft.get('counter_breakdown', 'нет данных')}",
        f"- Comfort: {draft.get('comfort_breakdown', 'нет данных')}",
        f"- Win conditions: {draft.get('win_conditions', 'нет данных')}",
        "",
        "## AI Analysis",
        f"- Status: {(ai.get('ai_status') or {}).get('message', 'AI-анализ недоступен')}",
        f"- Summary: {ai.get('summary', 'нет данных')}",
        f"- Data audit: {(ai.get('data_audit') or {}).get('short_user_warning', 'нет данных')}",
        f"- External context: {ai.get('external_context_summary', 'Подтвержденный внешний контекст не найден')}",
        f"- Forecast risks: {risks.get('full_critic_text', 'нет данных')}",
        "",
        "## Warnings",
    ]
    warnings = [*(payload.get("technical_warnings") or []), *(data_quality.get("warnings") or [])]
    lines.extend(f"- {warning}" for warning in warnings[:12])
    if not warnings:
        lines.append("- Критичных предупреждений нет.")
    return "\n".join(lines) + "\n"


def _pct(value: Any) -> str:
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "нет данных"


def _pp(value: Any) -> str:
    try:
        return f"{float(value) * 100:+.1f} п.п."
    except (TypeError, ValueError):
        return "нет данных"
