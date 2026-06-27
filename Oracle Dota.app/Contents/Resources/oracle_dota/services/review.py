from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..opendota import OpenDotaClient
from ..post_match_review import review_prediction_after_match
from .matches import safe_int


@dataclass(frozen=True)
class ReviewServiceConfig:
    cache_dir: Path

    @classmethod
    def from_env(cls) -> "ReviewServiceConfig":
        app_support_dir = Path.home() / "Library" / "Application Support" / "Oracle Dota"
        cache_dir = Path(os.environ.get("ORACLE_DOTA_CACHE_DIR", app_support_dir / "opendota-cache"))
        return cls(cache_dir=cache_dir)


def review_finished_match(payload: dict[str, Any], config: ReviewServiceConfig | None = None) -> dict[str, Any]:
    config = config or ReviewServiceConfig.from_env()
    prediction = payload.get("prediction")
    if not isinstance(prediction, dict):
        raise ValueError("prediction is required.")
    actual_result = payload.get("actual_result")
    if not isinstance(actual_result, dict):
        actual_result = {}
    match_details = payload.get("match_details")
    if not isinstance(match_details, dict) or not match_details:
        match_id = safe_int(payload.get("match_id"), 0) or safe_int((prediction.get("prediction_context") or {}).get("target_match_id"), 0)
        match_details = _client(config).get_match_detail(match_id) if match_id > 0 else {}
    if "team_a_won" not in actual_result:
        actual_result = dict(actual_result)
        actual_result["team_a_won"] = infer_team_a_result(prediction, actual_result, match_details)
    if prediction.get("team_a_side") and "team_a_side" not in actual_result:
        actual_result = dict(actual_result)
        actual_result["team_a_side"] = prediction.get("team_a_side")
    return {"review": review_prediction_after_match(prediction, actual_result, match_details)}


def infer_team_a_result(prediction: dict[str, Any], actual_result: dict[str, Any], match_details: dict[str, Any]) -> bool:
    if "radiant_win" in actual_result:
        radiant_win = bool(actual_result.get("radiant_win"))
    else:
        radiant_win = bool(match_details.get("radiant_win", False))
    team_a_side = str(prediction.get("team_a_side") or actual_result.get("team_a_side") or "").lower()
    if team_a_side == "radiant":
        return radiant_win
    if team_a_side == "dire":
        return not radiant_win
    context = prediction.get("prediction_context") or {}
    team_a_id = safe_int(prediction.get("team_a_id"), 0) or safe_int(context.get("team_a_id"), 0)
    radiant_team_id = safe_int(match_details.get("radiant_team_id"), 0) or safe_int(context.get("radiant_team_id"), 0)
    dire_team_id = safe_int(match_details.get("dire_team_id"), 0) or safe_int(context.get("dire_team_id"), 0)
    if team_a_id and radiant_team_id and team_a_id == radiant_team_id:
        return radiant_win
    if team_a_id and dire_team_id and team_a_id == dire_team_id:
        return not radiant_win
    return radiant_win


def _client(config: ReviewServiceConfig) -> OpenDotaClient:
    return OpenDotaClient(cache_dir=config.cache_dir, use_cache=True)
