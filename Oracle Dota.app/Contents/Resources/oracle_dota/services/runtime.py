from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..opendota import OpenDotaClient
from ..pro_database import MatchIngestionService, MatchUpdateScheduler, ProMatchDatabase
from ..report_export import export_prediction_json, export_prediction_markdown
from ..source_connections import SourceConnectionManager
from .matches import (
    load_live_matches as service_load_live_matches,
    load_match_detail_payload as service_load_match_detail_payload,
    load_matches as service_load_matches,
    load_pandascore_matches as service_load_pandascore_matches,
    optional_text,
)


ROOT_DIR = Path(os.environ.get("ORACLE_DOTA_ROOT", Path(__file__).resolve().parents[2]))
APP_SUPPORT_DIR = Path.home() / "Library" / "Application Support" / "Oracle Dota"
DEFAULT_CACHE_DIR = Path(os.environ.get("ORACLE_DOTA_CACHE_DIR", APP_SUPPORT_DIR / "opendota-cache"))


def load_matches(limit: int) -> list[dict[str, Any]]:
    return service_load_matches(limit, cache_dir=DEFAULT_CACHE_DIR, pandascore_secret_getter=source_manager().credential_store.get_secret)


def load_live_matches(limit: int) -> list[dict[str, Any]]:
    return service_load_live_matches(limit, cache_dir=DEFAULT_CACHE_DIR)


def load_pandascore_matches(limit: int) -> list[dict[str, Any]]:
    return service_load_pandascore_matches(limit, pandascore_secret_getter=source_manager().credential_store.get_secret)


def load_match_detail_payload(match_id: int) -> dict[str, Any]:
    return service_load_match_detail_payload(match_id, opendota_client=opendota_client())


def export_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    prediction = payload.get("prediction")
    if not isinstance(prediction, dict):
        raise ValueError("prediction is required.")
    export_format = (optional_text(payload.get("format")) or "markdown").lower()
    if export_format == "json":
        return {"format": "json", "content": export_prediction_json(prediction)}
    if export_format == "markdown":
        return {"format": "markdown", "content": export_prediction_markdown(prediction)}
    raise ValueError("Поддерживаются только markdown и json.")


def update_database(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    database = pro_database_from_payload(payload or {})
    scheduler = MatchUpdateScheduler(MatchIngestionService(database), database.registry)
    return scheduler.run_manual_update()


def source_manager() -> SourceConnectionManager:
    return SourceConnectionManager(ROOT_DIR / "data" / "pro_database", APP_SUPPORT_DIR / "source_credentials.json")


def pro_database_from_payload(payload: dict[str, Any]) -> ProMatchDatabase:
    from ..pro_database import DataSourceRegistry
    from ..pro_database.providers import OpenDotaProvider

    registry = DataSourceRegistry([OpenDotaProvider()])
    return ProMatchDatabase(ROOT_DIR / "data" / "pro_database", registry=registry)


def opendota_client(cache_ttl: int = 21_600) -> OpenDotaClient:
    return OpenDotaClient(
        cache_dir=DEFAULT_CACHE_DIR,
        cache_ttl_seconds=cache_ttl,
        use_cache=True,
    )


def int_param(params: dict[str, list[str]], key: str, default: int) -> int:
    values = params.get(key)
    if not values:
        return default
    return safe_int(values[0], default)


def safe_int(value: Any, default: int) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default
