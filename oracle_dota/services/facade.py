from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def load_current_matches(limit: int = 30) -> list[dict[str, Any]]:
    from .matches import load_matches
    from ..source_connections import SourceConnectionManager

    root_dir = Path(os.environ.get("ORACLE_DOTA_ROOT", Path(__file__).resolve().parents[2]))
    app_support_dir = Path.home() / "Library" / "Application Support" / "Oracle Dota"
    cache_dir = Path(os.environ.get("ORACLE_DOTA_CACHE_DIR", app_support_dir / "opendota-cache"))
    manager = SourceConnectionManager(root_dir / "data" / "pro_database", app_support_dir / "source_credentials.json")
    app_support_dir.mkdir(parents=True, exist_ok=True)
    return load_matches(limit, cache_dir=cache_dir, pandascore_secret_getter=manager.credential_store.get_secret)


def load_match_detail(match_id: int) -> dict[str, Any]:
    from .matches import load_match_detail_payload
    from ..opendota import OpenDotaClient

    app_support_dir = Path.home() / "Library" / "Application Support" / "Oracle Dota"
    cache_dir = Path(os.environ.get("ORACLE_DOTA_CACHE_DIR", app_support_dir / "opendota-cache"))
    client = OpenDotaClient(cache_dir=cache_dir, cache_ttl_seconds=21_600, use_cache=True)
    return load_match_detail_payload(match_id, opendota_client=client)


def predict_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    from .prediction import predict_from_payload as service_predict_from_payload

    return service_predict_from_payload(payload)


def review_finished_match(payload: dict[str, Any]) -> dict[str, Any]:
    from .review import review_finished_match as service_review_finished_match

    return service_review_finished_match(payload)
