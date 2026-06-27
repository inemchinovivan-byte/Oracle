from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ..report_export import sanitize_for_export


class PredictionSnapshotStore:
    def __init__(self, root: str | Path = "data/prediction_snapshots") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, match_id: int, prediction: dict[str, Any], metadata: dict[str, Any] | None = None) -> str:
        payload = {
            "match_id": match_id,
            "created_at": int(time.time()),
            "prediction": sanitize_for_export(prediction),
            "metadata": sanitize_for_export(metadata or {}),
        }
        path = self.root / f"{match_id}_{payload['created_at']}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(path)
