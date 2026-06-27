from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ExternalContextItem:
    source_name: str
    source_url: str
    published_at: int | None
    team: str | None
    context_type: str
    summary: str
    confidence: float
    raw_text_excerpt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "source_url": self.source_url,
            "published_at": self.published_at,
            "team": self.team,
            "context_type": self.context_type,
            "summary": self.summary,
            "confidence": self.confidence,
            "raw_text_excerpt": self.raw_text_excerpt,
        }


def parse_external_context(payload: Any) -> list[ExternalContextItem]:
    if not isinstance(payload, list):
        return []
    items: list[ExternalContextItem] = []
    for row in payload:
        if not isinstance(row, dict):
            continue
        source_name = _text(row.get("source_name"))
        source_url = _text(row.get("source_url"))
        summary = _text(row.get("summary"))
        context_type = _text(row.get("context_type")) or "manual_note"
        if not source_name or not source_url or not summary:
            continue
        items.append(
            ExternalContextItem(
                source_name=source_name,
                source_url=source_url,
                published_at=_int_or_none(row.get("published_at")),
                team=_text(row.get("team")),
                context_type=context_type,
                summary=summary,
                confidence=_clamp_float(row.get("confidence"), 0.0, 1.0, 0.6),
                raw_text_excerpt=_text(row.get("raw_text_excerpt")),
            )
        )
    return items


def external_context_to_dict(items: list[ExternalContextItem]) -> list[dict[str, Any]]:
    return [item.to_dict() for item in items]


def summarize_confirmed_external_context(items: list[ExternalContextItem]) -> str:
    confirmed = [item for item in items if item.source_name and item.source_url and item.summary]
    if not confirmed:
        return "Подтвержденный внешний контекст не найден."
    return " ".join(
        f"{item.team or 'Матч'}: {item.summary} Источник: {item.source_name}."
        for item in confirmed[:4]
    )


def _text(value: Any) -> str:
    return str(value or "").strip()


def _int_or_none(value: Any) -> int | None:
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _clamp_float(value: Any, low: float, high: float, default: float) -> float:
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError):
        return default
    return max(low, min(high, parsed))
