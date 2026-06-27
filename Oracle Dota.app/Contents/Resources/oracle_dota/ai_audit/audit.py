from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AIAuditResult:
    verdict: str
    main_risks: list[str]
    missing_data_risks: list[str]
    possible_model_blindspots: list[str]
    draft_interpretation: str
    role_detection_comment: str
    market_disagreement: str
    data_quality_comment: str
    confidence_comment: str
    should_lower_confidence: bool
    recommended_user_warning: str
    human_readable_summary: str
    used_openai_api: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


def run_ai_audit(payload: dict[str, Any], client: Any | None = None) -> AIAuditResult:
    if client is None:
        return _local_audit(payload, "OpenAI API не используется. Включен локальный mock-аудит.")
    try:
        response = client.json_chat(
            [
                {"role": "system", "content": "Return JSON. Audit the Dota prediction. Do not change final_probability."},
                {"role": "user", "content": str(payload)},
            ]
        )
    except Exception:
        return _local_audit(payload, "OpenAI API недоступен. Включен локальный mock-аудит.")
    return AIAuditResult(
        verdict=str(response.get("verdict", "use_with_caution")),
        main_risks=list(response.get("main_risks", [])),
        missing_data_risks=list(response.get("missing_data_risks", [])),
        possible_model_blindspots=list(response.get("possible_model_blindspots", [])),
        draft_interpretation=str(response.get("draft_interpretation", "")),
        role_detection_comment=str(response.get("role_detection_comment", "")),
        market_disagreement=str(response.get("market_disagreement", "")),
        data_quality_comment=str(response.get("data_quality_comment", "")),
        confidence_comment=str(response.get("confidence_comment", "")),
        should_lower_confidence=bool(response.get("should_lower_confidence", False)),
        recommended_user_warning=str(response.get("recommended_user_warning", "")),
        human_readable_summary=str(response.get("human_readable_summary", "")),
        used_openai_api=True,
    )


def _local_audit(payload: dict[str, Any], warning: str) -> AIAuditResult:
    missing = payload.get("missing_data_report") or []
    data_quality = payload.get("data_quality_report") or {}
    score = int(data_quality.get("data_quality_score", payload.get("data_quality_score", 0)) or 0)
    verdict = "do_not_trust" if score < 35 else "use_with_caution" if score < 70 or missing else "ok"
    return AIAuditResult(
        verdict=verdict,
        main_risks=["Низкое качество данных"] if score < 70 else [],
        missing_data_risks=[str(item.get("missing_field", item)) for item in missing[:6] if isinstance(item, dict)],
        possible_model_blindspots=["Отсутствующие признаки не подставляются средними значениями."],
        draft_interpretation="Локальный аудит не заменяет драфтовую модель.",
        role_detection_comment="Проверьте, подтверждены ли роли и линии.",
        market_disagreement="Проверьте расхождение с рынком, если рынок подключен.",
        data_quality_comment=f"Data Quality Score: {score}/100.",
        confidence_comment="Уверенность нужно снижать при missing data.",
        should_lower_confidence=score < 70 or bool(missing),
        recommended_user_warning="Использовать осторожно." if score < 70 or missing else "Критичных ограничений не найдено.",
        human_readable_summary=warning,
        used_openai_api=False,
        warnings=[warning],
    )
