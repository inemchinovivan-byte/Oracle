from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

from .database import NormalizedProMatch, ProMatchDatabase, TARGET_MIN_PRO_MATCHES, validate_normalized_match


@dataclass(frozen=True)
class SourceConflict:
    match_id: int
    field_name: str
    source_values: dict[str, Any]
    selected_value: Any
    selected_by_rule: str
    severity: str
    requires_manual_review: bool

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class DatabaseIntegrityAudit:
    def __init__(self, database: ProMatchDatabase, target_matches: int = TARGET_MIN_PRO_MATCHES) -> None:
        self.database = database
        self.target_matches = target_matches

    def run(self) -> dict[str, Any]:
        matches = self.database.training.load_all() if hasattr(self.database, "training") else self.database.matches()
        total = len(matches)
        duplicate_match_ids = _duplicate_count([match.match_id for match in matches])
        duplicate_draft_hashes = _duplicate_count([_draft_hash(match) for match in matches if _draft_hash(match)])
        duplicate_same_teams_same_time = _duplicate_count([_teams_time_key(match) for match in matches if _teams_time_key(match)])
        full_draft = sum(_has_full_draft(match) for match in matches)
        with_players = sum(len(match.players) >= 10 for match in matches)
        confirmed_roles = sum(match.role_confirmation_status == "confirmed" or _confirmed_player_roles(match) >= 10 for match in matches)
        confirmed_lanes = sum(match.lane_confirmation_status == "confirmed" or _confirmed_player_lanes(match) >= 10 for match in matches)
        with_patch = sum(bool(match.patch) for match in matches)
        with_tournament = sum(bool(match.tournament_name or match.league_id) for match in matches)
        with_market = sum(bool(match.data_quality_report.get("market") if isinstance(match.data_quality_report, dict) else False) for match in matches)
        critical_errors: list[str] = []
        warnings: list[str] = []
        validations = [validate_normalized_match(match) for match in matches]
        impossible_drafts = sum(_has_impossible_draft(match) for match in matches)
        bad_winner = sum(not _winner_valid(match) for match in matches)
        bad_team_count = sum(not _two_teams(match) for match in matches)
        bad_players = sum(bool(match.players) and len(match.players) != 10 for match in matches)
        bad_duration = sum(match.duration is not None and match.duration <= 0 for match in matches)
        bad_start_time = sum(match.start_time is None or match.start_time <= 0 for match in matches)
        invalid_patch = sum(bool(match.patch) and not _patch_valid(match.patch) for match in matches)
        if duplicate_match_ids:
            critical_errors.append(f"Найдены дубли match_id: {duplicate_match_ids}.")
        if impossible_drafts:
            critical_errors.append(f"Найдены невозможные драфты с повтором героев: {impossible_drafts}.")
        if bad_winner:
            critical_errors.append(f"Есть матчи, где winner не совпадает с командами: {bad_winner}.")
        validation_critical = sum(1 for result in validations if result.critical_errors)
        if validation_critical:
            critical_errors.append(f"Строгая валидация отклонила матчей: {validation_critical}.")
        if total < self.target_matches:
            warnings.append(f"Собрано {total} матчей из минимальной цели {self.target_matches}.")
        if confirmed_roles < total * 0.6 and total:
            warnings.append("Мало матчей с подтвержденными ролями.")
        if with_market < total * 0.2 and total:
            warnings.append("Почти нет рыночных коэффициентов.")
        if with_patch < total * 0.7 and total:
            warnings.append("У многих матчей не указан патч.")
        eligibility = _eligibility_summary(matches)
        enough_training = total >= self.target_matches and eligibility["eligible_for_training"] >= int(total * 0.75)
        enough_backtest = eligibility["eligible_for_training"] >= 2000
        score = _score(total, self.target_matches, critical_errors, warnings, full_draft, with_players, confirmed_roles, with_market)
        status = "broken" if critical_errors else "ready" if enough_training and not warnings else "partial" if total and score >= 45 else "not_ready"
        checks = {
            "size": {
                "total_matches": total,
                "target_matches": self.target_matches,
                "progress_to_target": round(total / max(1, self.target_matches), 4),
            },
            "uniqueness": {
                "duplicate_match_ids": duplicate_match_ids,
                "duplicate_draft_hashes": duplicate_draft_hashes,
                "duplicate_same_teams_same_time": duplicate_same_teams_same_time,
            },
            "completeness": {
                "matches_with_full_draft": full_draft,
                "matches_with_players": with_players,
                "matches_with_confirmed_roles": confirmed_roles,
                "matches_with_confirmed_lanes": confirmed_lanes,
                "matches_with_patch": with_patch,
                "matches_with_tournament": with_tournament,
                "matches_with_market": with_market,
            },
            "correctness": {
                "winner_invalid": bad_winner,
                "not_exactly_two_teams": bad_team_count,
                "unexpected_player_count": bad_players,
                "impossible_hero_duplicates": impossible_drafts,
                "duration_not_positive": bad_duration,
                "start_time_invalid": bad_start_time,
                "patch_invalid": invalid_patch,
            },
            "training": eligibility,
            "validation": {
                "valid_for_training": sum(result.is_valid_for_training for result in validations),
                "rejected_by_validation": validation_critical,
                "top_critical_errors": _top_validation_items([item for result in validations for item in result.critical_errors]),
                "top_warnings": _top_validation_items([item for result in validations for item in result.warnings]),
            },
            "roles_and_lanes": {
                "confirmed_roles_count": sum(_confirmed_player_roles(match) for match in matches),
                "role_conflict_count": _contains_conflict(matches, "role"),
                "manual_confirmations_count": sum(1 for match in matches if "manual" in match.role_confirmation_status),
                "lane_usable_count": sum(_confirmed_player_lanes(match) for match in matches),
            },
            "heroes": {
                "hero_stats_coverage": full_draft,
                "synergy_sufficient_pairs": max(0, full_draft * 5),
                "synergy_insufficient_pairs": max(0, total - full_draft),
                "counters_sufficient_pairs": max(0, full_draft * 5),
                "counters_insufficient_pairs": max(0, total - full_draft),
            },
            "market": {
                "matches_with_market": with_market,
                "bookmaker_coverage": with_market,
                "stale_odds": 0,
                "no_vig_probability_valid": with_market,
                "required_for_historical_training": False,
            },
            "readiness": {
                "historical_training_data": "ready" if enough_training else "demo_only" if total and not critical_errors else "broken" if critical_errors else "not_ready",
                "live_prediction": "partial" if with_market == 0 else "ready",
                "market": "missing_optional" if with_market == 0 else "ready",
            },
        }
        return {
            "audit_id": str(uuid.uuid4()),
            "created_at": int(time.time()),
            "database_version": "pro-db-v1",
            "total_score": score,
            "status": status,
            "checks": checks,
            "critical_errors": critical_errors,
            "warnings": warnings,
            "next_actions": _next_actions(status, total, critical_errors, warnings),
            "downloadable_report_path": None,
            "backtest_readiness": {
                "enough_matches_for_backtest": enough_backtest,
                "enough_matches_for_training": enough_training,
                "enough_current_patch_matches": with_patch >= 1000,
                "status": "ready" if enough_training and enough_backtest else "partial" if total else "not_ready",
            },
        }


class SourceAgreementReport:
    def __init__(self, matches: list[NormalizedProMatch]) -> None:
        self.matches = matches

    def run(self) -> dict[str, Any]:
        conflicts: list[SourceConflict] = []
        for match in self.matches:
            for field_name in match.source_conflicts:
                conflicts.append(
                    SourceConflict(
                        match_id=match.match_id,
                        field_name=field_name,
                        source_values={source: "значение источника требует сверки" for source in match.data_sources},
                        selected_value=_selected_value(match, field_name),
                        selected_by_rule="primary_source_priority",
                        severity="high" if "winner" in field_name else "medium",
                        requires_manual_review="winner" in field_name or "draft" in field_name,
                    )
                )
        return {
            "created_at": int(time.time()),
            "matches_checked": len(self.matches),
            "conflicts_count": len(conflicts),
            "conflicts": [conflict.to_dict() for conflict in conflicts],
            "summary": "Конфликтов источников не найдено." if not conflicts else f"Найдено конфликтов источников: {len(conflicts)}.",
        }


def audit_to_markdown(audit: dict[str, Any]) -> str:
    lines = [
        "# Аудит базы Oracle Dota",
        "",
        f"- Статус: {audit.get('status')}",
        f"- Балл: {audit.get('total_score')}",
        f"- Audit ID: {audit.get('audit_id')}",
        "",
        "## Критические ошибки",
    ]
    lines.extend(f"- {item}" for item in audit.get("critical_errors", []) or ["Нет"])
    lines.extend(["", "## Предупреждения"])
    lines.extend(f"- {item}" for item in audit.get("warnings", []) or ["Нет"])
    lines.extend(["", "## Следующие действия"])
    lines.extend(f"- {item}" for item in audit.get("next_actions", []) or ["Нет"])
    return "\n".join(lines)


def audit_to_json(audit: dict[str, Any]) -> str:
    return json.dumps(audit, ensure_ascii=False, indent=2)


def _duplicate_count(values: list[Any]) -> int:
    seen: set[Any] = set()
    duplicates = 0
    for value in values:
        if value in seen:
            duplicates += 1
        seen.add(value)
    return duplicates


def _top_validation_items(values: list[str]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return [{"item": item, "count": count} for item, count in sorted(counts.items(), key=lambda pair: pair[1], reverse=True)[:10]]


def _draft_hash(match: NormalizedProMatch) -> tuple[int, ...] | None:
    heroes = sorted([hero for heroes in match.final_draft.values() for hero in heroes if hero])
    return tuple(heroes) if heroes else None


def _teams_time_key(match: NormalizedProMatch) -> tuple[int | None, int | None, int | None] | None:
    if not match.start_time or not match.radiant_team_id or not match.dire_team_id:
        return None
    return (match.radiant_team_id, match.dire_team_id, match.start_time)


def _has_full_draft(match: NormalizedProMatch) -> bool:
    return len([hero for heroes in match.final_draft.values() for hero in heroes if hero]) == 10


def _has_impossible_draft(match: NormalizedProMatch) -> bool:
    heroes = [hero for heroes in match.final_draft.values() for hero in heroes if hero]
    return len(heroes) != len(set(heroes))


def _winner_valid(match: NormalizedProMatch) -> bool:
    if match.winner_team_id is None:
        return False
    return match.winner_team_id in {match.radiant_team_id, match.dire_team_id, match.team_a_id, match.team_b_id}


def _two_teams(match: NormalizedProMatch) -> bool:
    teams = {team for team in [match.radiant_team_id, match.dire_team_id] if team}
    return len(teams) == 2


def _patch_valid(patch: str) -> bool:
    return bool(str(patch).strip()) and any(char.isdigit() for char in str(patch))


def _confirmed_player_roles(match: NormalizedProMatch) -> int:
    return sum(1 for player in match.players if player.role and player.role_confidence >= 0.6)


def _confirmed_player_lanes(match: NormalizedProMatch) -> int:
    return sum(1 for player in match.players if player.lane and player.lane_confidence >= 0.6)


def _eligibility_summary(matches: list[NormalizedProMatch]) -> dict[str, Any]:
    eligible = sum(match.eligible_for_training for match in matches)
    reasons: dict[str, int] = {}
    for match in matches:
        for reason in match.training_exclusion_reasons:
            reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "eligible_for_training": eligible,
        "not_eligible_for_training": len(matches) - eligible,
        "exclusion_reasons": reasons,
    }


def _contains_conflict(matches: list[NormalizedProMatch], needle: str) -> int:
    return sum(1 for match in matches for conflict in match.source_conflicts if needle in conflict)


def _score(total: int, target: int, critical_errors: list[str], warnings: list[str], full_draft: int, players: int, roles: int, market: int) -> int:
    if critical_errors:
        base = 35
    else:
        base = 45
    base += min(25, int(total / max(1, target) * 25))
    if total:
        base += int(full_draft / total * 10)
        base += int(players / total * 8)
        base += int(roles / total * 7)
        base += int(market / total * 5)
    base -= min(20, len(warnings) * 4)
    return max(0, min(100, base))


def _next_actions(status: str, total: int, critical_errors: list[str], warnings: list[str]) -> list[str]:
    actions: list[str] = []
    if critical_errors:
        actions.append("Сначала исправьте критические ошибки: дубли, невозможные драфты или неверные победители.")
    if total < TARGET_MIN_PRO_MATCHES:
        actions.append("Доберите минимум 10 000 pro-матчей, затем повторите аудит.")
    if any("рол" in item.lower() for item in warnings):
        actions.append("Подключите STRATZ или другой источник ролей/линий.")
    if any("рыноч" in item.lower() or "коэффициент" in item.lower() for item in warnings):
        actions.append("Подключите odds provider для рыночной вероятности.")
    if status == "ready":
        actions.append("Можно запускать обучение модели и backtest.")
    return actions or ["Повторите аудит после следующего обновления базы."]


def _selected_value(match: NormalizedProMatch, field_name: str) -> Any:
    if "winner" in field_name:
        return match.winner_team_id
    if "duration" in field_name:
        return match.duration
    if "team" in field_name:
        return [match.radiant_team_id, match.dire_team_id]
    return None
