from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..models import PlayerHeroPick

CONFIRMED_ROLE_THRESHOLD = 0.85
PROBABLE_ROLE_THRESHOLD = 0.65


@dataclass(frozen=True)
class RoleEvidence:
    role: str | None
    lane: str | None
    confidence: float
    source: str
    direct: bool = False


@dataclass(frozen=True)
class RoleDetectionResult:
    hero_id: int
    hero_name: str
    player_id: int | None
    player_name: str
    predicted_role: str | None
    confirmed_role: str | None
    role_confidence: float
    role_sources: list[str]
    role_conflicts: list[str]
    lane: str | None
    lane_confidence: float
    lane_sources: list[str]
    requires_manual_confirmation: bool
    manual_confirmation_available: bool
    can_use_for_lane_matchup: bool
    can_use_for_player_comfort: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class RoleDetectionPipeline:
    def __init__(
        self,
        direct_evidence: dict[int, list[RoleEvidence]] | None = None,
        historical_evidence: dict[tuple[int, int], RoleEvidence] | None = None,
        hero_role_evidence: dict[int, RoleEvidence] | None = None,
    ) -> None:
        self.direct_evidence = direct_evidence or {}
        self.historical_evidence = historical_evidence or {}
        self.hero_role_evidence = hero_role_evidence or {}

    def detect(self, picks: list[PlayerHeroPick]) -> list[RoleDetectionResult]:
        results = [self._detect_pick(pick) for pick in picks]
        return self._apply_draft_logic(results)

    def _detect_pick(self, pick: PlayerHeroPick) -> RoleDetectionResult:
        evidence = [
            *self.direct_evidence.get(pick.account_id, []),
            *self.direct_evidence.get(pick.hero_id, []),
        ]
        historical = self.historical_evidence.get((pick.account_id, pick.hero_id))
        if historical:
            evidence.append(historical)
        hero_evidence = self.hero_role_evidence.get(pick.hero_id)
        if hero_evidence:
            evidence.append(hero_evidence)
        evidence = [row for row in evidence if row.role or row.lane]
        role_conflicts = _conflicts([row.role for row in evidence if row.role])
        best = max(evidence, key=lambda row: (row.direct, row.confidence), default=RoleEvidence(None, None, 0.0, "none"))
        role_sources = [row.source for row in evidence if row.role]
        lane_sources = [row.source for row in evidence if row.lane]
        confirmed_role = best.role if best.confidence >= CONFIRMED_ROLE_THRESHOLD and not role_conflicts else None
        lane = best.lane if best.confidence >= CONFIRMED_ROLE_THRESHOLD and not role_conflicts else None
        warnings = []
        if role_conflicts:
            warnings.append("Конфликт источников по роли. Требуется ручное подтверждение.")
        if best.confidence < PROBABLE_ROLE_THRESHOLD:
            warnings.append("Роль не подтверждена источниками. Lane matchup не используется как сильный фактор.")
        return RoleDetectionResult(
            hero_id=pick.hero_id,
            hero_name=pick.hero_name,
            player_id=pick.account_id or None,
            player_name=pick.player_name,
            predicted_role=best.role,
            confirmed_role=confirmed_role,
            role_confidence=best.confidence,
            role_sources=role_sources,
            role_conflicts=role_conflicts,
            lane=lane,
            lane_confidence=best.confidence if lane else 0.0,
            lane_sources=lane_sources,
            requires_manual_confirmation=best.confidence < CONFIRMED_ROLE_THRESHOLD or bool(role_conflicts),
            manual_confirmation_available=True,
            can_use_for_lane_matchup=best.confidence >= CONFIRMED_ROLE_THRESHOLD and not role_conflicts and bool(best.lane),
            can_use_for_player_comfort=best.confidence >= PROBABLE_ROLE_THRESHOLD and not role_conflicts,
            warnings=warnings,
        )

    def _apply_draft_logic(self, results: list[RoleDetectionResult]) -> list[RoleDetectionResult]:
        confirmed_roles = [result.confirmed_role for result in results if result.confirmed_role]
        duplicated = {role for role in confirmed_roles if confirmed_roles.count(role) > 1}
        if not duplicated:
            return results
        adjusted: list[RoleDetectionResult] = []
        for result in results:
            if result.confirmed_role in duplicated:
                adjusted.append(
                    RoleDetectionResult(
                        **{
                            **result.to_dict(),
                            "role_conflicts": [*result.role_conflicts, f"Две или больше карты претендуют на роль {result.confirmed_role}."],
                            "requires_manual_confirmation": True,
                            "can_use_for_lane_matchup": False,
                            "warnings": [*result.warnings, "Логическая проверка состава нашла конфликт ролей."],
                        }
                    )
                )
            else:
                adjusted.append(result)
        return adjusted


def manual_role_confirmation(result: RoleDetectionResult, role: str, lane: str, source: str = "manual") -> RoleDetectionResult:
    return RoleDetectionResult(
        **{
            **result.to_dict(),
            "confirmed_role": role,
            "role_confidence": 1.0,
            "role_sources": [*result.role_sources, source],
            "role_conflicts": [],
            "lane": lane,
            "lane_confidence": 1.0,
            "lane_sources": [*result.lane_sources, source],
            "requires_manual_confirmation": False,
            "manual_confirmation_available": True,
            "can_use_for_lane_matchup": True,
            "can_use_for_player_comfort": True,
            "warnings": [],
        }
    )


def _conflicts(roles: list[str]) -> list[str]:
    unique = set(roles)
    if len(unique) <= 1:
        return []
    return [f"Источники расходятся по роли: {', '.join(sorted(unique))}."]
