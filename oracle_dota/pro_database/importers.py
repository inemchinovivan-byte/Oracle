from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from typing import Any

from .database import ProMatchDatabase


def import_match_database_file(path: str | Path, database: ProMatchDatabase | None = None, source: str = "local_file") -> dict[str, Any]:
    database = database or ProMatchDatabase()
    path = Path(path)
    rows = _read_rows(path)
    imported = 0
    duplicates = 0
    rejected = 0
    errors: list[str] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            rejected += 1
            errors.append(f"row {index}: expected object")
            continue
        before_rejected = len(database.rejected_matches())
        result = database.add_raw(source, row)
        imported += int(result["saved"])
        duplicates += int(result["duplicate"])
        rejected += max(0, len(database.rejected_matches()) - before_rejected)
    status = database.status()
    return {
        "path": str(path),
        "rows_read": len(rows),
        "imported": imported,
        "duplicates": duplicates,
        "rejected": rejected,
        "errors": errors[:20],
        "valid_for_training": status.get("eligible_for_training", 0),
        "rejected_matches": status.get("rejected_matches", 0),
    }


def import_match_ids_file(path: str | Path, database: ProMatchDatabase | None = None) -> dict[str, Any]:
    rows = _read_rows(Path(path))
    payloads: list[dict[str, Any]] = []
    for row in rows:
        if isinstance(row, dict):
            match_id = row.get("match_id") or row.get("id")
        else:
            match_id = row
        payloads.append({"match_id": match_id})
    temp_path = Path(path)
    database = database or ProMatchDatabase()
    imported = 0
    duplicates = 0
    for payload in payloads:
        result = database.add_raw("local_match_ids", payload)
        imported += int(result["saved"])
        duplicates += int(result["duplicate"])
    return {"path": str(temp_path), "rows_read": len(payloads), "imported": imported, "duplicates": duplicates, "rejected": len(database.rejected_matches())}


def _read_rows(path: Path) -> list[Any]:
    suffix = path.suffix.lower()
    if suffix == ".zip":
        rows: list[Any] = []
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith("/"):
                    continue
                with archive.open(name) as handle:
                    rows.extend(_parse_bytes(Path(name), handle.read()))
        return rows
    return _parse_bytes(path, path.read_bytes())


def _parse_bytes(path: Path, data: bytes) -> list[Any]:
    suffix = path.suffix.lower()
    text = data.decode("utf-8-sig")
    if suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if suffix == ".json":
        payload = json.loads(text or "[]")
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict) and isinstance(payload.get("matches"), list):
            return payload["matches"]
        return [payload]
    if suffix == ".csv":
        return list(csv.DictReader(text.splitlines()))
    if suffix == ".parquet":
        try:
            import pandas as pd  # type: ignore
        except Exception as exc:
            raise RuntimeError("Parquet import требует pandas/pyarrow.") from exc
        return pd.read_parquet(path).to_dict("records")
    raise ValueError(f"Неподдерживаемый формат импорта: {suffix}")
