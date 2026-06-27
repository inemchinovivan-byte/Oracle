from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .external_context import ExternalContextItem, summarize_confirmed_external_context


@dataclass(frozen=True)
class AIConfig:
    enabled: bool = False
    provider: str = "mock"
    model: str = "local-rule-auditor"
    api_key: str = ""
    timeout_seconds: float = 10.0
    mock_mode: bool = True
    premium_model: str = "gpt-5.5-pro"
    reasoning_effort: str = "high"
    source: str = "defaults"

    @classmethod
    def from_env(cls) -> "AIConfig":
        return cls.from_sources()

    @classmethod
    def from_sources(cls, interface_settings: dict[str, Any] | None = None, env_path: str | Path | None = None) -> "AIConfig":
        dotenv = _read_dotenv(env_path or _default_env_path())
        interface = {str(key): str(value).strip() for key, value in (interface_settings or {}).items() if value is not None}

        def setting(key: str, default: str = "") -> tuple[str, str]:
            env_value = os.environ.get(key)
            if env_value is not None and env_value.strip():
                return env_value.strip(), "environment"
            dotenv_value = dotenv.get(key)
            if dotenv_value is not None and dotenv_value.strip():
                return dotenv_value.strip(), ".env"
            interface_value = interface.get(key)
            if interface_value is not None and interface_value.strip():
                return interface_value.strip(), "interface"
            return default, "defaults"

        api_key, key_source = setting("AI_API_KEY")
        enabled_text, enabled_source = setting("AI_ENABLED", "0")
        mock_text, mock_source = setting("AI_MOCK_MODE", "1")
        provider, provider_source = setting("AI_PROVIDER", "mock")
        model, model_source = setting("AI_MODEL", "local-rule-auditor")
        premium_model, _premium_source = setting("AI_MODEL_PREMIUM", "gpt-5.5-pro")
        reasoning, _reasoning_source = setting("AI_REASONING_EFFORT", "high")
        timeout_text, _timeout_source = setting("AI_TIMEOUT", "10")
        source = key_source if key_source != "defaults" else enabled_source if enabled_source != "defaults" else provider_source if provider_source != "defaults" else model_source
        enabled = enabled_text.lower() in {"1", "true", "yes", "on"} and bool(api_key)
        mock_mode = mock_text.lower() not in {"0", "false", "no", "off"} or not api_key
        return cls(
            enabled=enabled,
            provider=provider or "mock",
            model=model or "local-rule-auditor",
            api_key=api_key,
            timeout_seconds=_float_value(timeout_text, 10.0),
            mock_mode=mock_mode,
            premium_model=premium_model or "gpt-5.5-pro",
            reasoning_effort=reasoning or "high",
            source=source,
        )

    @property
    def masked_api_key(self) -> str:
        return mask_api_key(self.api_key)


@dataclass(frozen=True)
class AIAnalysisInput:
    team_a: str
    team_b: str
    prediction_mode: str
    pre_draft_probability: float | None
    post_draft_probability: float | None
    probability_delta: float | None
    model_probability: float
    final_probability: float
    confidence: str
    data_quality: dict[str, Any] | None
    leakage_check: dict[str, Any] | None
    criteria: list[dict[str, Any]]
    draft_breakdown: dict[str, Any] | None
    lane_breakdown: dict[str, Any] | None
    synergy_breakdown: dict[str, Any] | None
    counter_breakdown: dict[str, Any] | None
    comfort_breakdown: dict[str, Any] | None
    win_conditions: dict[str, Any] | None
    external_context: list[ExternalContextItem] = field(default_factory=list)
    technical_warnings: list[str] = field(default_factory=list)
    model_version: str = "heuristic-v1"


@dataclass(frozen=True)
class AIAnalysisResult:
    summary: str
    why_favorite: str
    main_factors: list[str]
    data_audit: dict[str, Any]
    draft_analysis: dict[str, Any]
    external_context_summary: str
    forecast_risks: dict[str, Any]
    scenario_where_underdog_wins: str
    manual_checks: list[str]
    final_human_report: str
    enabled: bool
    provider: str
    model: str
    ai_status: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "why_favorite": self.why_favorite,
            "main_factors": self.main_factors,
            "data_audit": self.data_audit,
            "draft_analysis": self.draft_analysis,
            "external_context_summary": self.external_context_summary,
            "forecast_risks": self.forecast_risks,
            "scenario_where_underdog_wins": self.scenario_where_underdog_wins,
            "manual_checks": self.manual_checks,
            "final_human_report": self.final_human_report,
            "enabled": self.enabled,
            "provider": self.provider,
            "model": self.model,
            "ai_status": self.ai_status,
        }


def build_ai_input(
    prediction_payload: dict[str, Any],
    external_context: list[ExternalContextItem] | None = None,
    model_version: str = "heuristic-v1",
) -> AIAnalysisInput:
    draft = prediction_payload.get("draft_breakdown") or {}
    return AIAnalysisInput(
        team_a=str(prediction_payload.get("team_a") or "Team A"),
        team_b=str(prediction_payload.get("team_b") or "Team B"),
        prediction_mode=str(prediction_payload.get("prediction_mode") or "pre_draft"),
        pre_draft_probability=_optional_float(draft.get("pre_draft_probability")),
        post_draft_probability=_optional_float(draft.get("post_draft_probability")),
        probability_delta=_optional_float(draft.get("draft_probability_delta")),
        model_probability=float(prediction_payload.get("model_probability") or prediction_payload.get("team_a_probability") or 0.5),
        final_probability=float(prediction_payload.get("team_a_probability") or 0.5),
        confidence=str(prediction_payload.get("confidence") or "низкая"),
        data_quality=prediction_payload.get("data_quality"),
        leakage_check=prediction_payload.get("leakage_report"),
        criteria=list(prediction_payload.get("criteria") or []),
        draft_breakdown=prediction_payload.get("draft_breakdown"),
        lane_breakdown=draft.get("lane_breakdown"),
        synergy_breakdown=draft.get("synergy_breakdown"),
        counter_breakdown=draft.get("counter_breakdown"),
        comfort_breakdown=draft.get("comfort_breakdown"),
        win_conditions=draft.get("win_conditions"),
        external_context=external_context or [],
        technical_warnings=list(prediction_payload.get("technical_warnings") or []),
        model_version=model_version,
    )


def run_ai_analysis(input_data: AIAnalysisInput, config: AIConfig | None = None) -> AIAnalysisResult:
    config = config or AIConfig.from_env()
    report = generate_ai_report(input_data, config)
    data_audit = audit_prediction_data_with_ai(input_data, config)
    draft = analyze_draft_with_ai(input_data, config)
    external = summarize_external_context_with_ai(input_data, config)
    critic = criticize_forecast_with_ai(input_data, config)
    final = (
        f"{report['summary']} {report['why_favorite']} "
        f"Надежность данных: {data_audit['reliability_level']}. "
        f"{external} Главный риск: {critic['short_critic_summary']}"
    )
    return AIAnalysisResult(
        summary=report["summary"],
        why_favorite=report["why_favorite"],
        main_factors=report["main_factors"],
        data_audit=data_audit,
        draft_analysis=draft,
        external_context_summary=external,
        forecast_risks=critic,
        scenario_where_underdog_wins=critic["scenario_where_underdog_wins"],
        manual_checks=data_audit["manual_checks"],
        final_human_report=final,
        enabled=config.enabled,
        provider=config.provider,
        model=config.model,
        ai_status=check_ai_connection(config),
    )


def check_ai_connection(config: AIConfig | None = None) -> dict[str, Any]:
    config = config or AIConfig.from_sources()
    if config.mock_mode and not config.api_key:
        return {
            "enabled": False,
            "provider": config.provider,
            "model": config.model,
            "connected": False,
            "status": "mock",
            "message": "API-ключ не указан. Основной прогноз работает, AI-анализ отключен.",
            "masked_key": "",
            "source": config.source,
        }
    if not config.api_key:
        return {
            "enabled": False,
            "provider": config.provider,
            "model": config.model,
            "connected": False,
            "status": "missing_key",
            "message": "API-ключ не указан. Укажите ключ в настройках или .env.",
            "masked_key": "",
            "source": config.source,
        }
    if config.provider not in {"openai", "mock"}:
        return {
            "enabled": config.enabled,
            "provider": config.provider,
            "model": config.model,
            "connected": False,
            "status": "unsupported_provider",
            "message": "Выбранный AI-провайдер пока не поддерживается.",
            "masked_key": config.masked_api_key,
            "source": config.source,
        }
    if config.provider == "openai" and not config.model:
        return {
            "enabled": config.enabled,
            "provider": config.provider,
            "model": config.model,
            "connected": False,
            "status": "model_unavailable",
            "message": "Модель не указана. Выберите gpt-5.5 или gpt-5.5-pro.",
            "masked_key": config.masked_api_key,
            "source": config.source,
        }
    return {
        "enabled": config.enabled,
        "provider": config.provider,
        "model": config.model,
        "connected": config.enabled and bool(config.api_key),
        "status": "connected" if config.enabled and bool(config.api_key) else "disabled",
        "message": "ИИ подключен и готов к работе" if config.enabled and bool(config.api_key) else "ИИ выключен в настройках.",
        "masked_key": config.masked_api_key,
        "source": config.source,
    }


def mask_api_key(api_key: str) -> str:
    key = str(api_key or "").strip()
    if not key:
        return ""
    if len(key) <= 8:
        return key[:2] + "..." + key[-2:]
    return key[:3] + "..." + key[-4:]


def generate_ai_report(input_data: AIAnalysisInput, config: AIConfig | None = None) -> dict[str, Any]:
    favorite, favorite_prob, underdog = _favorite(input_data)
    factors = _top_factor_labels(input_data, favorite, limit=4)
    confidence_note = _confidence_note(input_data)
    return {
        "summary": f"Модель дает {favorite} {favorite_prob * 100:.1f}% на победу. Это вероятность модели, не гарантия.",
        "why_favorite": f"{favorite} выше из-за факторов: {', '.join(factors) if factors else 'явного преимущества по факторам нет'}.",
        "main_factors": factors,
        "confidence_text": confidence_note,
        "underdog": underdog,
        "ai_probability_override": None,
    }


def audit_prediction_data_with_ai(input_data: AIAnalysisInput, config: AIConfig | None = None) -> dict[str, Any]:
    quality = input_data.data_quality or {}
    warnings = list(input_data.technical_warnings)
    warnings.extend(str(item) for item in quality.get("warnings", []) if item)
    missing = list(quality.get("missing_data", []) or [])
    blocking = list(quality.get("blocking_issues", []) or [])
    leakage = input_data.leakage_check or {}

    if not leakage.get("leakage_check_passed", False):
        blocking.append("Проверка утечки данных неполная: нет надежной временной границы или исключений target-матча.")
    if not input_data.draft_breakdown and input_data.prediction_mode == "post_draft":
        missing.append("Нет полного драфтового breakdown для режима после пиков/live.")
    if not any(row.get("key") == "player_hero_comfort" and row.get("available") for row in input_data.criteria):
        missing.append("Нет полноценной истории комфорта игроков на выбранных героях.")
    if not any(row.get("key") == "market_odds" and row.get("available") for row in input_data.criteria):
        missing.append("Нет подтвержденных коэффициентов букмекеров.")

    score = float(quality.get("score", 0) or 0)
    if score >= 75 and not blocking:
        reliability = "high"
    elif score >= 55 and not blocking:
        reliability = "medium"
    elif score >= 35:
        reliability = "low"
    else:
        reliability = "critical"

    manual_checks = [
        "Проверить актуальный состав и возможных стендинов по официальным источникам.",
        "Проверить, не вышел ли новый патч между историческими матчами и текущей картой.",
    ]
    if missing:
        manual_checks.append("Закрыть недостающие данные: " + "; ".join(missing[:3]) + ".")
    return {
        "reliability_level": reliability,
        "main_data_problems": _unique([*blocking, *missing, *warnings])[:8],
        "what_can_distort_prediction": _unique([
            "маленькая история команд",
            "неполный или поздно загруженный драфт",
            "замены состава без подтвержденного источника",
            "неучтенный рыночный сдвиг коэффициентов",
        ]),
        "manual_checks": manual_checks,
        "short_user_warning": "Данных мало, риск ошибки повышен." if reliability in {"low", "critical"} else "Критичных проблем данных не видно.",
        "full_data_audit_text": (
            f"Data Quality Score: {score:.0f}/100. Уровень надежности: {reliability}. "
            f"Найдено проблем: {len(_unique([*blocking, *missing, *warnings]))}."
        ),
    }


def analyze_draft_with_ai(input_data: AIAnalysisInput, config: AIConfig | None = None) -> dict[str, Any]:
    if not input_data.draft_breakdown:
        return {
            "summary": "Драфт не передан или неполный, поэтому AI-разбор драфта ограничен.",
            "lanes": "Нет надежного lane breakdown.",
            "synergy": "Нет данных по синергии.",
            "counters": "Нет данных по контрпикам.",
            "comfort": "Нет данных по комфорту.",
            "win_conditions": "Win conditions не определены.",
            "where_draft_can_fail": ["Неполный драфт может скрывать ключевые контрпики."],
        }
    win = input_data.win_conditions or {}
    return {
        "summary": "Драфт разобран по линиям, синергии, контрпикам, комфорту и условиям победы.",
        "lanes": _lane_text(input_data.lane_breakdown),
        "synergy": _delta_text(input_data.synergy_breakdown, "synergy_delta"),
        "counters": _delta_text(input_data.counter_breakdown, "counter_delta"),
        "comfort": _delta_text(input_data.comfort_breakdown, "player_delta"),
        "win_conditions": {
            input_data.team_a: win.get("team_a_win_condition", "нет данных"),
            input_data.team_b: win.get("team_b_win_condition", "нет данных"),
        },
        "where_draft_can_fail": list((input_data.draft_breakdown or {}).get("draft_warnings", []) or [])[:6],
    }


def summarize_external_context_with_ai(input_data: AIAnalysisInput, config: AIConfig | None = None) -> str:
    return summarize_confirmed_external_context(input_data.external_context)


def criticize_forecast_with_ai(input_data: AIAnalysisInput, config: AIConfig | None = None) -> dict[str, Any]:
    favorite, favorite_prob, underdog = _favorite(input_data)
    risks = []
    data_audit = audit_prediction_data_with_ai(input_data, config)
    if data_audit["reliability_level"] in {"low", "critical"}:
        risks.append("качество данных низкое")
    if abs(favorite_prob - 0.5) < 0.06:
        risks.append("матч близкий, перевес небольшой")
    if not input_data.draft_breakdown:
        risks.append("нет полного драфтового разбора")
    if not input_data.external_context:
        risks.append("внешний контекст не подтвержден источниками")
    risks.extend(data_audit["main_data_problems"][:3])
    risk_level = "high" if len(risks) >= 5 else "medium" if len(risks) >= 2 else "low"
    scenario = (
        f"{underdog} выигрывает, если переживает сильную фазу {favorite}, "
        "получает лучшие стартовые линии или использует неучтенный фактор состава/патча."
    )
    return {
        "risk_level": risk_level,
        "top_reasons_model_can_be_wrong": _unique(risks)[:8],
        "fragile_assumptions": [
            "история команд отражает текущую форму",
            "игроки играют на заявленных героях и ролях",
            "нет скрытой замены состава или болезни",
        ],
        "scenario_where_underdog_wins": scenario,
        "overconfidence_warnings": _overconfidence_warnings(input_data, favorite_prob),
        "short_critic_summary": _unique(risks)[0] if risks else "главный риск не выделяется, но прогноз не является гарантией",
        "full_critic_text": f"Почему прогноз может ошибиться: {', '.join(_unique(risks) or ['Dota остается высокодисперсионной игрой'])}.",
    }


def _favorite(input_data: AIAnalysisInput) -> tuple[str, float, str]:
    if input_data.final_probability >= 0.5:
        return input_data.team_a, input_data.final_probability, input_data.team_b
    return input_data.team_b, 1 - input_data.final_probability, input_data.team_a


def _top_factor_labels(input_data: AIAnalysisInput, favorite: str, limit: int) -> list[str]:
    sign = 1 if favorite == input_data.team_a else -1
    rows = [
        row for row in input_data.criteria
        if row.get("available", True) and sign * float(row.get("advantage") or 0) > 0.03
    ]
    rows.sort(key=lambda row: abs(float(row.get("contribution") or 0)), reverse=True)
    return [str(row.get("label") or row.get("key")) for row in rows[:limit]]


def _confidence_note(input_data: AIAnalysisInput) -> str:
    if "низ" in input_data.confidence:
        return "Уверенность низкая: вероятность стоит читать осторожно."
    if "выс" in input_data.confidence:
        return "Уверенность выше средней, но это не гарантия результата."
    return "Уверенность средняя: есть факторы за фаворита и заметные риски."


def _lane_text(lane: dict[str, Any] | None) -> str:
    if not lane:
        return "Нет надежного lane breakdown."
    return f"Radiant lane score {float(lane.get('lane_score_radiant') or 0):.2f}, Dire {float(lane.get('lane_score_dire') or 0):.2f}."


def _delta_text(payload: dict[str, Any] | None, key: str) -> str:
    if not payload:
        return "нет данных"
    delta = float(payload.get(key) or 0)
    if abs(delta) < 0.03:
        return "примерно равный показатель"
    return "преимущество Team A" if delta > 0 else "преимущество Team B"


def _overconfidence_warnings(input_data: AIAnalysisInput, favorite_prob: float) -> list[str]:
    warnings: list[str] = []
    quality_score = float((input_data.data_quality or {}).get("score", 0) or 0)
    if favorite_prob >= 0.62 and quality_score < 60:
        warnings.append("Вероятность фаворита высокая при средних/слабых данных.")
    if favorite_prob >= 0.58 and not input_data.external_context:
        warnings.append("Нет подтвержденного внешнего контекста для проверки состава и мотивации.")
    return warnings


def _unique(items: list[Any]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item or "").strip()
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result


def _optional_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _float_env(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


def _float_value(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _default_env_path() -> Path:
    return Path(__file__).resolve().parent.parent / ".env"


def _read_dotenv(path: str | Path) -> dict[str, str]:
    candidate = Path(path)
    if not candidate.exists():
        return {}
    result: dict[str, str] = {}
    try:
        lines = candidate.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            result[key] = value
    return result
