from __future__ import annotations

import json
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from .features import clamp
from .models import Criterion


@dataclass(frozen=True)
class HeroStatsBuildResult:
    output_path: str
    matches_requested: int
    matches_filtered: int
    matches_used: int
    heroes: int
    pairs: int
    matchups: int
    since_start_time: int | None = None
    since_label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": self.output_path,
            "matches_requested": self.matches_requested,
            "matches_filtered": self.matches_filtered,
            "matches_used": self.matches_used,
            "heroes": self.heroes,
            "pairs": self.pairs,
            "matchups": self.matchups,
            "since_start_time": self.since_start_time,
            "since": self.since_label,
        }


@dataclass(frozen=True)
class HeroStatsDataset:
    heroes: dict[str, dict[str, Any]]
    pairs: dict[str, dict[str, Any]]
    matchups: dict[str, dict[str, Any]]
    matches_used: int = 0

    @classmethod
    def from_file(cls, path: str | Path) -> "HeroStatsDataset":
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls(
            heroes=_dict_or_empty(payload.get("heroes")),
            pairs=_dict_or_empty(payload.get("pairs")),
            matchups=_dict_or_empty(payload.get("matchups")),
            matches_used=int(payload.get("matches_used", 0) or 0),
        )


class CounterTable:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, int]] = {}

    def add(self, key: str, won: bool) -> None:
        row = self.rows.setdefault(key, {"games": 0, "wins": 0})
        row["games"] += 1
        if won:
            row["wins"] += 1

    def to_dict(self) -> dict[str, dict[str, float | int]]:
        return {
            key: {
                "games": value["games"],
                "wins": value["wins"],
                "winrate": _safe_rate(value["wins"], value["games"]),
            }
            for key, value in sorted(self.rows.items())
        }


def build_hero_stats_dataset(
    match_details: list[dict],
    output_path: str | Path,
    *,
    since_start_time: int | None = None,
    since_label: str | None = None,
    source_matches_requested: int | None = None,
) -> HeroStatsBuildResult:
    hero_table = CounterTable()
    radiant_table = CounterTable()
    dire_table = CounterTable()
    pair_table = CounterTable()
    matchup_table = CounterTable()
    requested_matches = source_matches_requested if source_matches_requested is not None else len(match_details)
    filtered_matches = max(0, requested_matches - len(match_details))
    used_matches = 0

    for detail in match_details:
        if since_start_time is not None and int(detail.get("start_time", 0) or 0) < since_start_time:
            filtered_matches += 1
            continue
        draft = _extract_draft(detail)
        if draft is None:
            continue
        radiant_heroes, dire_heroes, radiant_win = draft
        used_matches += 1

        for hero_id in radiant_heroes:
            hero_table.add(str(hero_id), radiant_win)
            radiant_table.add(str(hero_id), radiant_win)
        for hero_id in dire_heroes:
            hero_table.add(str(hero_id), not radiant_win)
            dire_table.add(str(hero_id), not radiant_win)

        for pair in combinations(sorted(radiant_heroes), 2):
            pair_table.add(_pair_key(pair), radiant_win)
        for pair in combinations(sorted(dire_heroes), 2):
            pair_table.add(_pair_key(pair), not radiant_win)

        for radiant_hero in radiant_heroes:
            for dire_hero in dire_heroes:
                matchup_table.add(_matchup_key(radiant_hero, dire_hero), radiant_win)
                matchup_table.add(_matchup_key(dire_hero, radiant_hero), not radiant_win)

    payload = {
        "generated_at": int(time.time()),
        "matches_requested": requested_matches,
        "matches_filtered": filtered_matches,
        "matches_used": used_matches,
        "filters": {
            "since_start_time": since_start_time,
            "since": since_label,
        },
        "heroes": hero_table.to_dict(),
        "radiant_heroes": radiant_table.to_dict(),
        "dire_heroes": dire_table.to_dict(),
        "pairs": pair_table.to_dict(),
        "matchups": matchup_table.to_dict(),
    }

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    return HeroStatsBuildResult(
        output_path=str(output),
        matches_requested=requested_matches,
        matches_filtered=filtered_matches,
        matches_used=used_matches,
        heroes=len(payload["heroes"]),
        pairs=len(payload["pairs"]),
        matchups=len(payload["matchups"]),
        since_start_time=since_start_time,
        since_label=since_label,
    )


def hero_stats_criteria(
    team_a_hero_ids: list[int],
    team_b_hero_ids: list[int],
    dataset: HeroStatsDataset | None,
) -> tuple[list[Criterion], list[str]]:
    if dataset is None:
        return [], []
    if len(team_a_hero_ids) != 5 or len(team_b_hero_ids) != 5:
        return [], ["Статистика героев не применена: у одной или обеих команд неполный драфт."]

    criteria = [
        _hero_winrate_criterion(team_a_hero_ids, team_b_hero_ids, dataset),
        _pair_winrate_criterion(team_a_hero_ids, team_b_hero_ids, dataset),
        _matchup_winrate_criterion(team_a_hero_ids, team_b_hero_ids, dataset),
    ]
    available = sum(criterion.available for criterion in criteria)
    notes = []
    if available < len(criteria):
        notes.append("По части статистики героев мало матчей: эти критерии показаны как ориентир и слабее влияют на прогноз.")
    return criteria, notes


def _hero_winrate_criterion(
    team_a_hero_ids: list[int],
    team_b_hero_ids: list[int],
    dataset: HeroStatsDataset,
) -> Criterion:
    a_score, a_sample = _average_rows(dataset.heroes, [str(hero_id) for hero_id in team_a_hero_ids])
    b_score, b_sample = _average_rows(dataset.heroes, [str(hero_id) for hero_id in team_b_hero_ids])
    sample = min(a_sample, b_sample)
    return Criterion(
        key="hero_stats_winrate",
        label="Герои: общий винрейт",
        weight=0.10,
        advantage=clamp((a_score - b_score) / 0.18, -1.0, 1.0),
        team_a_percent=a_score * 100,
        team_b_percent=b_score * 100,
        explanation=f"Средний исторический винрейт выбранных героев в собранной базе; минимальная выборка {sample}.",
        available=sample >= 5,
    )


def _pair_winrate_criterion(
    team_a_hero_ids: list[int],
    team_b_hero_ids: list[int],
    dataset: HeroStatsDataset,
) -> Criterion:
    a_keys = [_pair_key(pair) for pair in combinations(sorted(team_a_hero_ids), 2)]
    b_keys = [_pair_key(pair) for pair in combinations(sorted(team_b_hero_ids), 2)]
    a_score, a_sample = _average_rows(dataset.pairs, a_keys)
    b_score, b_sample = _average_rows(dataset.pairs, b_keys)
    sample = min(a_sample, b_sample)
    return Criterion(
        key="hero_stats_pairs",
        label="Герои: синергия пар",
        weight=0.08,
        advantage=clamp((a_score - b_score) / 0.20, -1.0, 1.0),
        team_a_percent=a_score * 100,
        team_b_percent=b_score * 100,
        explanation=f"Средний винрейт пар героев в одной команде по собранной базе; минимальная выборка {sample}.",
        available=sample >= 5,
    )


def _matchup_winrate_criterion(
    team_a_hero_ids: list[int],
    team_b_hero_ids: list[int],
    dataset: HeroStatsDataset,
) -> Criterion:
    a_keys = [_matchup_key(a, b) for a in team_a_hero_ids for b in team_b_hero_ids]
    b_keys = [_matchup_key(b, a) for b in team_b_hero_ids for a in team_a_hero_ids]
    a_score, a_sample = _average_rows(dataset.matchups, a_keys)
    b_score, b_sample = _average_rows(dataset.matchups, b_keys)
    sample = min(a_sample, b_sample)
    return Criterion(
        key="hero_stats_matchups",
        label="Герои: матчапы",
        weight=0.10,
        advantage=clamp((a_score - b_score) / 0.18, -1.0, 1.0),
        team_a_percent=a_score * 100,
        team_b_percent=b_score * 100,
        explanation=f"Средний винрейт герой-против-героя по собранной базе; минимальная выборка {sample}.",
        available=sample >= 10,
    )


def _extract_draft(detail: dict) -> tuple[list[int], list[int], bool] | None:
    players = detail.get("players")
    if not isinstance(players, list):
        return None

    radiant_heroes: list[int] = []
    dire_heroes: list[int] = []
    for player in players:
        if not isinstance(player, dict):
            continue
        hero_id = int(player.get("hero_id", 0) or 0)
        player_slot = int(player.get("player_slot", 0) or 0)
        if hero_id <= 0:
            continue
        if player_slot < 128:
            radiant_heroes.append(hero_id)
        else:
            dire_heroes.append(hero_id)

    if len(radiant_heroes) != 5 or len(dire_heroes) != 5:
        return None
    return radiant_heroes, dire_heroes, bool(detail.get("radiant_win", False))


def _pair_key(pair: tuple[int, int]) -> str:
    return f"{pair[0]}+{pair[1]}"


def _matchup_key(hero_id: int, opponent_hero_id: int) -> str:
    return f"{hero_id}_vs_{opponent_hero_id}"


def _safe_rate(wins: int, games: int) -> float:
    if games <= 0:
        return 0.0
    return wins / games


def _average_rows(table: dict[str, dict[str, Any]], keys: list[str]) -> tuple[float, int]:
    total_weight = 0
    weighted_rate = 0.0
    for key in keys:
        row = table.get(key)
        if not row:
            continue
        games = int(row.get("games", 0) or 0)
        winrate = float(row.get("winrate", 0.5))
        if games <= 0:
            continue
        total_weight += games
        weighted_rate += winrate * games
    if total_weight <= 0:
        return 0.5, 0
    return weighted_rate / total_weight, total_weight


def _dict_or_empty(value: Any) -> dict[str, dict[str, Any]]:
    if isinstance(value, dict):
        return value
    return {}
