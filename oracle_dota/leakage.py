from __future__ import annotations

from dataclasses import dataclass

from .models import MatchRecord


@dataclass(frozen=True)
class LeakageReport:
    leakage_check_passed: bool
    excluded_target_match: bool
    excluded_future_matches_count: int
    matches_without_start_time_count: int
    history_warnings: list[str]

    def to_dict(self) -> dict[str, object]:
        return {
            "leakage_check_passed": self.leakage_check_passed,
            "excluded_target_match": self.excluded_target_match,
            "excluded_future_matches_count": self.excluded_future_matches_count,
            "matches_without_start_time_count": self.matches_without_start_time_count,
            "history_warnings": self.history_warnings,
        }


def filter_matches_before_target(
    matches: list[MatchRecord],
    target_match_id: int | None = None,
    target_start_time: int | None = None,
    prediction_timestamp: int | None = None,
) -> tuple[list[MatchRecord], LeakageReport]:
    filtered: list[MatchRecord] = []
    excluded_target_match = False
    excluded_future_matches_count = 0
    matches_without_start_time_count = 0
    warnings: list[str] = []

    if target_match_id is None and target_start_time is None and prediction_timestamp is None:
        warnings.append("Нет target_match_id, target_start_time и prediction_timestamp: история не может быть полностью проверена на утечку.")

    for match in matches:
        if target_match_id is not None and match.match_id == target_match_id:
            excluded_target_match = True
            continue

        if match.start_time <= 0:
            matches_without_start_time_count += 1
            warnings.append(f"У матча {match.match_id} нет start_time: он оставлен, но проверка времени неполная.")
            filtered.append(match)
            continue

        if target_start_time is not None and match.start_time >= target_start_time:
            excluded_future_matches_count += 1
            continue

        if prediction_timestamp is not None and match.start_time > prediction_timestamp:
            excluded_future_matches_count += 1
            continue

        filtered.append(match)

    leakage_check_passed = not (
        target_match_id is None
        and target_start_time is None
        and prediction_timestamp is None
    )
    return filtered, LeakageReport(
        leakage_check_passed=leakage_check_passed,
        excluded_target_match=excluded_target_match,
        excluded_future_matches_count=excluded_future_matches_count,
        matches_without_start_time_count=matches_without_start_time_count,
        history_warnings=warnings,
    )


def combine_leakage_reports(reports: list[LeakageReport]) -> LeakageReport:
    return LeakageReport(
        leakage_check_passed=all(report.leakage_check_passed for report in reports) if reports else False,
        excluded_target_match=any(report.excluded_target_match for report in reports),
        excluded_future_matches_count=sum(report.excluded_future_matches_count for report in reports),
        matches_without_start_time_count=sum(report.matches_without_start_time_count for report in reports),
        history_warnings=[warning for report in reports for warning in report.history_warnings],
    )
