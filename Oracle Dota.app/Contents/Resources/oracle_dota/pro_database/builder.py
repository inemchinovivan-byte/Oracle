from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .database import ProMatchDatabase, TARGET_IDEAL_PRO_MATCHES, TARGET_MIN_PRO_MATCHES
from .providers import OpenDotaProvider


class ProDatabaseBuilder:
    def __init__(self, database: ProMatchDatabase, provider: OpenDotaProvider | None = None) -> None:
        self.database = database
        self.provider = provider or OpenDotaProvider()
        self.progress_path = database.root / "build_progress.json"

    def build_pro_database(self, target_valid_matches: int = TARGET_MIN_PRO_MATCHES, batch_size: int = 100) -> dict[str, Any]:
        progress = self._load_progress()
        before_match_id = progress.get("before_match_id")
        stats = {
            "started_at": int(time.time()),
            "discovered": 0,
            "already_known": 0,
            "fetched": 0,
            "normalized": 0,
            "valid_for_training": 0,
            "rejected": 0,
            "failed": 0,
            "average_quality_score": 0.0,
            "estimated_progress_to_10k": 0.0,
            "estimated_progress_to_25k": 0.0,
            "stopped_reason": "",
        }
        known_ids = self.database.existing_match_ids()
        while self.database.status_fast().get("eligible_for_training", 0) < target_valid_matches:
            rows = self.provider.fetch_recent_pro_matches(limit=batch_size, before_match_id=before_match_id)
            if not rows:
                stats["stopped_reason"] = "source_returned_no_more_matches"
                break
            stats["discovered"] += len(rows)
            for row in rows:
                match_id = int(row.get("match_id", 0) or 0)
                if match_id <= 0:
                    stats["failed"] += 1
                    continue
                before_match_id = match_id
                if match_id in known_ids:
                    stats["already_known"] += 1
                    continue
                try:
                    detail = self.provider.fetch_match_details(match_id)
                    result = self.database.add_match_fast("opendota", {**row, **detail})
                except Exception:
                    stats["failed"] += 1
                    continue
                known_ids.add(match_id)
                stats["fetched"] += 1
                stats["normalized"] += int(result["saved"])
            self._save_progress(before_match_id, stats)
            status = self.database.status_fast()
            stats["valid_for_training"] = int(status.get("eligible_for_training", 0) or 0)
            stats["rejected"] = int(status.get("rejected_matches", 0) or 0)
            stats["average_quality_score"] = float(status.get("score", 0) or 0)
            stats["estimated_progress_to_10k"] = stats["valid_for_training"] / TARGET_MIN_PRO_MATCHES
            stats["estimated_progress_to_25k"] = stats["valid_for_training"] / TARGET_IDEAL_PRO_MATCHES
            if len(rows) < batch_size:
                stats["stopped_reason"] = "source_returned_no_more_matches"
                break
        stats["finished_at"] = int(time.time())
        stats["stopped_reason"] = stats["stopped_reason"] or "target_reached"
        self._save_progress(before_match_id, stats)
        return stats

    def build_pro_database_fast(
        self,
        target_valid_matches: int = TARGET_MIN_PRO_MATCHES,
        *,
        progress: Any | None = None,
    ) -> dict[str, Any]:
        """Эффективный сбор: O(1) ингест на матч + пагинация через less_than_match_id.

        Докачиваемый: уже сохранённые матчи пропускаются. progress(dict) —
        необязательный колбэк для индикации хода.
        """
        say = progress or (lambda _payload: None)
        known_ids = self.database.existing_match_ids()
        valid_count = sum(1 for path in self.database.training.root.glob("*.json") if path.stem.isdigit())
        cursor = self._load_progress().get("before_match_id")
        stats = {"discovered": 0, "fetched": 0, "valid": valid_count, "rejected": 0, "failed": 0, "stopped_reason": ""}

        while valid_count < target_valid_matches:
            rows = self.provider.fetch_recent_pro_matches(limit=100, before_match_id=cursor)
            if not rows:
                stats["stopped_reason"] = "source_returned_no_more_matches"
                break
            stats["discovered"] += len(rows)
            for row in rows:
                match_id = int(row.get("match_id", 0) or 0)
                if match_id <= 0:
                    continue
                cursor = match_id
                if match_id in known_ids:
                    continue
                known_ids.add(match_id)
                try:
                    detail = self.provider.fetch_match_details(match_id)
                    outcome = self.database.add_match_fast("opendota", {**row, **detail})
                except Exception:
                    stats["failed"] += 1
                    continue
                stats["fetched"] += 1
                if outcome["valid"]:
                    valid_count += 1
                else:
                    stats["rejected"] += 1
                if valid_count >= target_valid_matches:
                    break
            stats["valid"] = valid_count
            self._save_progress(cursor, stats)
            say({**stats, "target": target_valid_matches})
            if len(rows) < 100:
                stats["stopped_reason"] = "source_returned_no_more_matches"
                break

        stats["stopped_reason"] = stats["stopped_reason"] or "target_reached"
        self._save_progress(cursor, stats)
        return stats

    def update_pro_database(self) -> dict[str, Any]:
        current = int(self.database.status_fast().get("eligible_for_training", 0) or 0)
        return self.build_pro_database_fast(target_valid_matches=max(TARGET_MIN_PRO_MATCHES, current + 100))

    def resume_database_build(self) -> dict[str, Any]:
        return self.build_pro_database_fast()

    def _load_progress(self) -> dict[str, Any]:
        if not self.progress_path.exists():
            return {}
        try:
            return json.loads(self.progress_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_progress(self, before_match_id: int | None, stats: dict[str, Any]) -> None:
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        self.progress_path.write_text(json.dumps({"before_match_id": before_match_id, "stats": stats}, ensure_ascii=False, indent=2), encoding="utf-8")
