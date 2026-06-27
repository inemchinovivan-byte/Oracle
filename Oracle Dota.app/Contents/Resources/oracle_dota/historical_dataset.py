from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .data_quality import evaluate_data_quality
from .draft_analysis import build_draft_breakdown
from .draft import hero_names_from_ids
from .features import weighted_win_rate
from .leakage import combine_leakage_reports, filter_matches_before_target
from .models import PredictionContext, ProMatchRecord, TeamProfile


@dataclass(frozen=True)
class HistoricalDatasetRow:
    match_id: int
    start_time: int
    patch: str | None
    league_id: int | None
    league_tier: str | None
    series_type: str | None
    radiant_team_id: int
    dire_team_id: int
    radiant_win: bool
    pre_draft_features: dict[str, float]
    draft_features: dict[str, float]
    lane_features: dict[str, float]
    synergy_features: dict[str, float]
    counter_features: dict[str, float]
    comfort_features: dict[str, float]
    win_condition_features: dict[str, float]
    data_quality_score: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "start_time": self.start_time,
            "patch": self.patch,
            "league_id": self.league_id,
            "league_tier": self.league_tier,
            "series_type": self.series_type,
            "radiant_team_id": self.radiant_team_id,
            "dire_team_id": self.dire_team_id,
            "radiant_win": self.radiant_win,
            "pre_draft_features": self.pre_draft_features,
            "draft_features": self.draft_features,
            "lane_features": self.lane_features,
            "synergy_features": self.synergy_features,
            "counter_features": self.counter_features,
            "comfort_features": self.comfort_features,
            "win_condition_features": self.win_condition_features,
            "data_quality_score": self.data_quality_score,
            "warnings": self.warnings,
        }


def build_historical_dataset(
    matches: list[ProMatchRecord],
    profiles_by_team_id: dict[int, TeamProfile],
    *,
    match_details_by_id: dict[int, dict[str, Any]] | None = None,
    patch_by_match_id: dict[int, str] | None = None,
    league_id_by_match_id: dict[int, int] | None = None,
    league_tier_by_match_id: dict[int, str] | None = None,
    series_type_by_match_id: dict[int, str] | None = None,
    min_history: int = 5,
) -> list[HistoricalDatasetRow]:
    rows: list[HistoricalDatasetRow] = []
    for match in sorted(matches, key=lambda row: row.start_time):
        radiant = profiles_by_team_id.get(match.radiant_team_id)
        dire = profiles_by_team_id.get(match.dire_team_id)
        warnings: list[str] = []
        if radiant is None or dire is None:
            continue
        prior_radiant, report_r = filter_matches_before_target(
            radiant.matches,
            target_match_id=match.match_id,
            target_start_time=match.start_time,
            prediction_timestamp=max(0, match.start_time - 1),
        )
        prior_dire, report_d = filter_matches_before_target(
            dire.matches,
            target_match_id=match.match_id,
            target_start_time=match.start_time,
            prediction_timestamp=max(0, match.start_time - 1),
        )
        leakage = combine_leakage_reports([report_r, report_d])
        if len(prior_radiant) < min_history or len(prior_dire) < min_history:
            warnings.append("Недостаточно истории до начала матча.")
        context = PredictionContext(
            target_match_id=match.match_id,
            target_start_time=match.start_time,
            prediction_timestamp=max(0, match.start_time - 1),
            patch=(patch_by_match_id or {}).get(match.match_id),
            league_id=(league_id_by_match_id or {}).get(match.match_id),
            league_tier=(league_tier_by_match_id or {}).get(match.match_id),
            series_type=(series_type_by_match_id or {}).get(match.match_id),
            radiant_team_id=match.radiant_team_id,
            dire_team_id=match.dire_team_id,
            team_a_id=match.radiant_team_id,
            team_b_id=match.dire_team_id,
            side_assignment_known=True,
        )
        radiant_profile = TeamProfile(match.radiant_team_id, match.radiant_name or radiant.name, prior_radiant)
        dire_profile = TeamProfile(match.dire_team_id, match.dire_name or dire.name, prior_dire)
        quality = evaluate_data_quality(radiant_profile, dire_profile, context, [], leakage, False, "pre_draft")
        radiant_ids, dire_ids = _hero_ids_from_detail((match_details_by_id or {}).get(match.match_id, {}))
        draft_breakdown: dict[str, Any] | None = None
        if len(radiant_ids) == 5 and len(dire_ids) == 5:
            draft_breakdown = build_draft_breakdown(
                hero_names_from_ids(radiant_ids),
                hero_names_from_ids(dire_ids),
                side_a="radiant",
                pre_draft_probability=0.5,
            )
        else:
            warnings.append("Полный драфт не найден; draft/lane/synergy/counter features оставлены нейтральными.")

        rows.append(
            HistoricalDatasetRow(
                match_id=match.match_id,
                start_time=match.start_time,
                patch=context.patch,
                league_id=context.league_id,
                league_tier=context.league_tier,
                series_type=context.series_type,
                radiant_team_id=match.radiant_team_id,
                dire_team_id=match.dire_team_id,
                radiant_win=match.radiant_win,
                pre_draft_features=_pre_draft_features(prior_radiant, prior_dire),
                draft_features=_draft_features(draft_breakdown),
                lane_features=_lane_features(draft_breakdown),
                synergy_features=_named_delta(draft_breakdown, "synergy_breakdown", "synergy_delta"),
                counter_features=_named_delta(draft_breakdown, "counter_breakdown", "counter_delta"),
                comfort_features=_comfort_features(draft_breakdown),
                win_condition_features=_win_condition_features(draft_breakdown),
                data_quality_score=quality.score,
                warnings=[*warnings, *leakage.history_warnings, *quality.warnings],
            )
        )
    return rows


def save_historical_dataset(rows: list[HistoricalDatasetRow], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump([row.to_dict() for row in rows], handle, ensure_ascii=False, indent=2)


def _pre_draft_features(radiant_matches: list[Any], dire_matches: list[Any]) -> dict[str, float]:
    return {
        "team_a_recent_form": weighted_win_rate(radiant_matches),
        "team_b_recent_form": weighted_win_rate(dire_matches),
        "team_a_history_count": float(len(radiant_matches)),
        "team_b_history_count": float(len(dire_matches)),
        "team_a_elo_proxy": weighted_win_rate(radiant_matches) - 0.5,
        "team_b_elo_proxy": weighted_win_rate(dire_matches) - 0.5,
    }


def _draft_features(draft: dict[str, Any] | None) -> dict[str, float]:
    if not draft:
        return {"draft_score_delta": 0.0, "draft_confidence": 0.0}
    return {
        "draft_score_delta": float(draft.get("draft_score", 0.5) or 0.5) - 0.5,
        "draft_confidence": float(draft.get("draft_confidence", 0.0) or 0.0),
    }


def _lane_features(draft: dict[str, Any] | None) -> dict[str, float]:
    lane = (draft or {}).get("lane_breakdown") or {}
    radiant = float(lane.get("lane_score_radiant", 0.5) or 0.5)
    dire = float(lane.get("lane_score_dire", 0.5) or 0.5)
    return {"lane_delta": radiant - dire}


def _named_delta(draft: dict[str, Any] | None, group: str, key: str) -> dict[str, float]:
    payload = (draft or {}).get(group) or {}
    return {key: float(payload.get(key, 0.0) or 0.0)}


def _comfort_features(draft: dict[str, Any] | None) -> dict[str, float]:
    comfort = (draft or {}).get("comfort_breakdown") or {}
    return {
        "comfort_delta": float(comfort.get("player_delta", 0.0) or 0.0),
        "team_comfort_delta": float(comfort.get("team_delta", 0.0) or 0.0),
    }


def _win_condition_features(draft: dict[str, Any] | None) -> dict[str, float]:
    components = (draft or {}).get("component_deltas") or {}
    return {
        "win_condition_delta": float(components.get("win_condition_delta", 0.0) or 0.0),
        "early_delta": float(components.get("early_delta", 0.0) or 0.0),
        "late_delta": float(components.get("late_delta", 0.0) or 0.0),
    }


def _hero_ids_from_detail(detail: dict[str, Any]) -> tuple[list[int], list[int]]:
    players = detail.get("players")
    if not isinstance(players, list):
        return [], []
    radiant: list[int] = []
    dire: list[int] = []
    for player in players:
        if not isinstance(player, dict):
            continue
        hero_id = int(player.get("hero_id", 0) or 0)
        slot = int(player.get("player_slot", 0) or 0)
        if hero_id <= 0:
            continue
        if slot < 128:
            radiant.append(hero_id)
        else:
            dire.append(hero_id)
    return radiant, dire
