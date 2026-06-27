from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MatchRecord:
    match_id: int
    team_id: int
    team_name: str
    opposing_team_id: int | None
    opposing_team_name: str | None
    radiant: bool
    won: bool
    duration_seconds: int
    start_time: int


@dataclass(frozen=True)
class TeamProfile:
    team_id: int
    name: str
    matches: list[MatchRecord]


@dataclass(frozen=True)
class PlayerHeroPick:
    account_id: int
    player_name: str
    hero_id: int
    hero_name: str
    lane_role: int = 0


@dataclass(frozen=True)
class ProMatchRecord:
    match_id: int
    radiant_team_id: int
    dire_team_id: int
    radiant_name: str
    dire_name: str
    radiant_win: bool
    duration_seconds: int
    start_time: int


@dataclass(frozen=True)
class PredictionContext:
    target_match_id: int | None = None
    target_start_time: int | None = None
    prediction_timestamp: int | None = None
    patch: str | None = None
    league_id: int | None = None
    league_tier: str | None = None
    series_type: str | None = None
    radiant_team_id: int | None = None
    dire_team_id: int | None = None
    team_a_id: int | None = None
    team_b_id: int | None = None
    side_assignment_known: bool = False
    draft_available: bool = False
    draft_complete: bool = False
    lineups_known: bool = False
    market_odds_available: bool = False
    match_status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_match_id": self.target_match_id,
            "target_start_time": self.target_start_time,
            "prediction_timestamp": self.prediction_timestamp,
            "patch": self.patch,
            "league_id": self.league_id,
            "league_tier": self.league_tier,
            "series_type": self.series_type,
            "radiant_team_id": self.radiant_team_id,
            "dire_team_id": self.dire_team_id,
            "team_a_id": self.team_a_id,
            "team_b_id": self.team_b_id,
            "side_assignment_known": self.side_assignment_known,
            "draft_available": self.draft_available,
            "draft_complete": self.draft_complete,
            "lineups_known": self.lineups_known,
            "market_odds_available": self.market_odds_available,
            "match_status": self.match_status,
        }


@dataclass(frozen=True)
class Criterion:
    key: str
    label: str
    weight: float
    advantage: float
    team_a_percent: float
    team_b_percent: float
    explanation: str
    available: bool = True

    @property
    def contribution(self) -> float:
        if not self.available:
            return 0.0
        return self.weight * self.advantage

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "weight": self.weight,
            "advantage": self.advantage,
            "contribution": self.contribution,
            "team_a_percent": self.team_a_percent,
            "team_b_percent": self.team_b_percent,
            "available": self.available,
            "explanation": self.explanation,
        }


@dataclass(frozen=True)
class Prediction:
    team_a_name: str
    team_b_name: str
    team_a_probability: float
    team_b_probability: float
    confidence: str
    criteria: list[Criterion]
    notes: list[str]
    model_probability: float | None = None
    prediction_mode: str = "pre_draft"
    data_quality: dict[str, Any] | None = None
    technical_warnings: list[str] | None = None
    leakage_report: dict[str, Any] | None = None
    draft_breakdown: dict[str, Any] | None = None
    ai_analysis: dict[str, Any] | None = None
    ml_result: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        model_probability = self.model_probability if self.model_probability is not None else self.team_a_probability
        return {
            "team_a": self.team_a_name,
            "team_b": self.team_b_name,
            "team_a_probability": self.team_a_probability,
            "team_b_probability": self.team_b_probability,
            "model_probability": model_probability,
            "confidence": self.confidence,
            "prediction_mode": self.prediction_mode,
            "data_quality": self.data_quality,
            "technical_warnings": self.technical_warnings or [],
            "leakage_report": self.leakage_report,
            "draft_breakdown": self.draft_breakdown,
            "ai_analysis": self.ai_analysis,
            "ml_result": self.ml_result,
            "criteria": [criterion.to_dict() for criterion in self.criteria],
            "notes": self.notes,
        }
