"""Обучение и честная оценка модели прогноза по базе pro_database.

Все признаки считаются ОДНИМ хронологическим проходом с накоплением состояния:
для каждого матча признак вычисляется по данным строго ДО этого матча, а
состояние обновляется только ПОСЛЕ — поэтому утечки будущего нет по построению.

Признаки (с точки зрения Radiant):
- elo_diff      — разница глобального Elo команд (главный сигнал силы);
- form_diff     — разница недавней формы (winrate последних карт);
- hero_wr_diff  — разница базовых винрейтов пикнутых героев;
- player_wr_diff— разница винрейтов игроков на их героях.

Метка: radiant_win. Оценка — на временном сплите (старые матчи в train,
свежие в test), чтобы число честно отражало прогноз «вперёд во времени».
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass
from math import exp, log
from pathlib import Path
from typing import Any, Iterable

BASE_ELO = 1500.0
ELO_K = 24.0
ELO_SCALE = 200.0  # нормировка elo_diff к ~единичному масштабу для логрегрессии
FORM_WINDOW = 10
HERO_PRIOR = 30.0
PLAYER_PRIOR = 12.0

FEATURE_KEYS = ("elo_diff", "form_diff", "hero_wr_diff", "player_wr_diff")


@dataclass
class MatchFacts:
    match_id: int
    start_time: int
    radiant_team_id: int
    dire_team_id: int
    radiant_win: bool
    radiant_hero_ids: list[int]
    dire_hero_ids: list[int]
    radiant_pairs: list[tuple[int, int]]  # (account_id, hero_id)
    dire_pairs: list[tuple[int, int]]


# ---------------------------------------------------------------------------
# Чтение фактов из pro_database
# ---------------------------------------------------------------------------


def facts_from_pro_database(matches: Iterable[Any]) -> list[MatchFacts]:
    facts: list[MatchFacts] = []
    for match in matches:
        if not getattr(match, "is_valid_for_training", False) and not getattr(match, "eligible_for_training", False):
            continue
        radiant_id = match.radiant_team_id
        dire_id = match.dire_team_id
        start_time = match.start_time
        radiant_win = _radiant_win(match)
        if not radiant_id or not dire_id or not start_time or radiant_win is None:
            continue
        r_heroes, d_heroes, r_pairs, d_pairs = _draft_and_players(match)
        if len(r_heroes) != 5 or len(d_heroes) != 5:
            continue
        facts.append(
            MatchFacts(
                match_id=int(match.match_id),
                start_time=int(start_time),
                radiant_team_id=int(radiant_id),
                dire_team_id=int(dire_id),
                radiant_win=bool(radiant_win),
                radiant_hero_ids=r_heroes,
                dire_hero_ids=d_heroes,
                radiant_pairs=r_pairs,
                dire_pairs=d_pairs,
            )
        )
    facts.sort(key=lambda f: (f.start_time, f.match_id))
    return facts


def _radiant_win(match: Any) -> bool | None:
    if match.radiant_win is not None:
        return bool(match.radiant_win)
    if match.winner_side in ("radiant", "dire"):
        return match.winner_side == "radiant"
    if match.winner_team_id and match.radiant_team_id and match.dire_team_id:
        if match.winner_team_id == match.radiant_team_id:
            return True
        if match.winner_team_id == match.dire_team_id:
            return False
    return None


def _draft_and_players(match: Any) -> tuple[list[int], list[int], list[tuple[int, int]], list[tuple[int, int]]]:
    draft = match.final_draft or {}
    r_heroes = [int(h) for h in (draft.get("radiant") or []) if h]
    d_heroes = [int(h) for h in (draft.get("dire") or []) if h]
    radiant_set, dire_set = set(r_heroes), set(d_heroes)
    r_pairs: list[tuple[int, int]] = []
    d_pairs: list[tuple[int, int]] = []
    for player in match.players or []:
        account_id = getattr(player, "account_id", None)
        hero_id = getattr(player, "hero_id", None)
        if not account_id or not hero_id:
            continue
        # team_id у игроков из нормализатора pro_database = None, поэтому сторону
        # определяем по принадлежности героя к финальному драфту (он надёжен).
        hero_id = int(hero_id)
        if hero_id in radiant_set:
            r_pairs.append((int(account_id), hero_id))
        elif hero_id in dire_set:
            d_pairs.append((int(account_id), hero_id))
    return r_heroes, d_heroes, r_pairs, d_pairs


# ---------------------------------------------------------------------------
# Хронологический проход: признаки (leak-free) + накопление состояния
# ---------------------------------------------------------------------------


class RunningState:
    def __init__(self) -> None:
        self.elo: dict[int, float] = {}
        self.form: dict[int, deque[int]] = defaultdict(lambda: deque(maxlen=FORM_WINDOW))
        self.hero: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])  # [games, wins]
        self.player: dict[tuple[int, int], list[float]] = defaultdict(lambda: [0.0, 0.0])

    def features(self, fact: MatchFacts) -> dict[str, float]:
        return self.features_for(
            fact.radiant_team_id,
            fact.dire_team_id,
            fact.radiant_hero_ids,
            fact.dire_hero_ids,
            fact.radiant_pairs,
            fact.dire_pairs,
        )

    def features_for(
        self,
        radiant_team_id: int,
        dire_team_id: int,
        radiant_hero_ids: list[int],
        dire_hero_ids: list[int],
        radiant_pairs: list[tuple[int, int]],
        dire_pairs: list[tuple[int, int]],
    ) -> dict[str, float]:
        r_elo = self.elo.get(radiant_team_id, BASE_ELO)
        d_elo = self.elo.get(dire_team_id, BASE_ELO)
        r_form = _mean(self.form.get(radiant_team_id))
        d_form = _mean(self.form.get(dire_team_id))
        r_hero = _shrunk(_sum_stats(self.hero, radiant_hero_ids), HERO_PRIOR)
        d_hero = _shrunk(_sum_stats(self.hero, dire_hero_ids), HERO_PRIOR)
        r_player = _shrunk(_sum_stats(self.player, radiant_pairs), PLAYER_PRIOR)
        d_player = _shrunk(_sum_stats(self.player, dire_pairs), PLAYER_PRIOR)
        return {
            "elo_diff": (r_elo - d_elo) / ELO_SCALE,
            "form_diff": r_form - d_form,
            "hero_wr_diff": r_hero - d_hero,
            "player_wr_diff": r_player - d_player,
        }

    def update(self, fact: MatchFacts) -> None:
        r_id, d_id = fact.radiant_team_id, fact.dire_team_id
        r_elo = self.elo.get(r_id, BASE_ELO)
        d_elo = self.elo.get(d_id, BASE_ELO)
        expected_r = 1.0 / (1.0 + 10 ** ((d_elo - r_elo) / 400.0))
        actual_r = 1.0 if fact.radiant_win else 0.0
        self.elo[r_id] = r_elo + ELO_K * (actual_r - expected_r)
        self.elo[d_id] = d_elo + ELO_K * ((1 - actual_r) - (1 - expected_r))
        self.form[r_id].append(1 if fact.radiant_win else 0)
        self.form[d_id].append(0 if fact.radiant_win else 1)
        for hero_id in fact.radiant_hero_ids:
            self.hero[hero_id][0] += 1
            self.hero[hero_id][1] += 1 if fact.radiant_win else 0
        for hero_id in fact.dire_hero_ids:
            self.hero[hero_id][0] += 1
            self.hero[hero_id][1] += 0 if fact.radiant_win else 1
        for pair in fact.radiant_pairs:
            self.player[pair][0] += 1
            self.player[pair][1] += 1 if fact.radiant_win else 0
        for pair in fact.dire_pairs:
            self.player[pair][0] += 1
            self.player[pair][1] += 0 if fact.radiant_win else 1

    def elo_ratings(self) -> dict[int, float]:
        return dict(self.elo)


def build_feature_rows(facts: list[MatchFacts]) -> list[dict[str, Any]]:
    state = RunningState()
    rows: list[dict[str, Any]] = []
    for fact in facts:
        features = state.features(fact)
        rows.append({**features, "radiant_win": 1 if fact.radiant_win else 0, "start_time": fact.start_time})
        state.update(fact)
    return rows


class StatsEngine:
    """Состояние Elo/формы/винрейтов «на сейчас» для прогноза предстоящих матчей.

    Строится одним проходом по всей истории pro_database; затем
    features_for(...) даёт те же признаки, на которых обучалась модель.
    """

    def __init__(self, state: RunningState, last_start_time: int) -> None:
        self.state = state
        self.last_start_time = last_start_time

    @classmethod
    def from_facts(cls, facts: list[MatchFacts]) -> "StatsEngine":
        state = RunningState()
        last = 0
        for fact in facts:
            state.update(fact)
            last = max(last, fact.start_time)
        return cls(state, last)

    @classmethod
    def from_pro_database(cls, database: Any) -> "StatsEngine":
        return cls.from_facts(facts_from_pro_database(database.matches()))

    def features_for(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        return self.state.features_for(*args, **kwargs)

    def predict_radiant(self, model: dict[str, Any], features: dict[str, float]) -> float:
        keys = model.get("feature_keys") or list(FEATURE_KEYS)
        raw = _sigmoid(
            float(model.get("intercept", 0.0))
            + sum(float(model.get("coefficients", {}).get(k, 0.0)) * features.get(k, 0.0) for k in keys)
        )
        temperature = float((model.get("calibration") or {}).get("temperature", 1.0) or 1.0)
        return _apply_temperature(raw, temperature)


# ---------------------------------------------------------------------------
# Обучение логистической регрессии + температурная калибровка
# ---------------------------------------------------------------------------


def train_and_evaluate(
    rows: list[dict[str, Any]],
    *,
    test_fraction: float = 0.25,
    epochs: int = 800,
    learning_rate: float = 0.3,
    l2: float = 0.001,
) -> dict[str, Any]:
    if len(rows) < 50:
        raise ValueError(f"Слишком мало строк для обучения: {len(rows)}.")
    rows = sorted(rows, key=lambda r: r["start_time"])
    split = int(len(rows) * (1 - test_fraction))
    train, test = rows[:split], rows[split:]

    weights = {key: 0.0 for key in FEATURE_KEYS}
    bias = 0.0
    n = len(train)
    for _ in range(epochs):
        g_bias = 0.0
        grads = {key: 0.0 for key in FEATURE_KEYS}
        for row in train:
            pred = _sigmoid(bias + sum(weights[k] * row[k] for k in FEATURE_KEYS))
            err = pred - row["radiant_win"]
            g_bias += err
            for k in FEATURE_KEYS:
                grads[k] += err * row[k]
        bias -= learning_rate * g_bias / n
        for k in FEATURE_KEYS:
            weights[k] -= learning_rate * (grads[k] / n + l2 * weights[k])

    raw_train = [_sigmoid(bias + sum(weights[k] * row[k] for k in FEATURE_KEYS)) for row in train]
    temperature = _fit_temperature(raw_train, [row["radiant_win"] for row in train])

    def predict(row: dict[str, Any]) -> float:
        raw = _sigmoid(bias + sum(weights[k] * row[k] for k in FEATURE_KEYS))
        return _apply_temperature(raw, temperature)

    test_probs = [predict(row) for row in test]
    test_labels = [row["radiant_win"] for row in test]
    model = {
        "model_version": "oracle-logistic-v2",
        "intercept": bias,
        "coefficients": weights,
        "calibration": {"temperature": temperature, "bias": 0.0},
        "feature_keys": list(FEATURE_KEYS),
        "feature_importance": {k: abs(v) for k, v in weights.items()},
        "training_rows": len(train),
        "metrics": {
            "test_rows": len(test),
            "test_accuracy": _accuracy(test_probs, test_labels),
            "test_log_loss": _log_loss(test_probs, test_labels),
            "test_brier": _brier(test_probs, test_labels),
            "test_calibration_error": _calibration_error(test_probs, test_labels),
            "elo_only_log_loss": _log_loss(
                [_sigmoid(row["elo_diff"] * ELO_SCALE / 173.0) for row in test], test_labels
            ),
            "elo_only_accuracy": _accuracy(
                [_sigmoid(row["elo_diff"]) for row in test], test_labels
            ),
            "base_rate_radiant": sum(test_labels) / len(test_labels),
        },
    }
    return model


def save_model(model: dict[str, Any], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(model, handle, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Численные утилиты
# ---------------------------------------------------------------------------


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1 / (1 + exp(-value))
    z = exp(value)
    return z / (1 + z)


def _apply_temperature(probability: float, temperature: float) -> float:
    p = min(0.999, max(0.001, probability))
    logit = log(p / (1 - p))
    return _sigmoid(logit / max(0.2, temperature))


def _fit_temperature(probs: list[float], labels: list[float]) -> float:
    best_t, best_loss = 1.0, float("inf")
    for t in (0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.8, 2.2):
        loss = _log_loss([_apply_temperature(p, t) for p in probs], labels)
        if loss < best_loss:
            best_loss, best_t = loss, t
    return best_t


def _log_loss(probs: list[float], labels: list[float]) -> float:
    return sum(
        -(y * log(max(0.001, min(0.999, p))) + (1 - y) * log(max(0.001, min(0.999, 1 - p))))
        for p, y in zip(probs, labels)
    ) / len(labels)


def _brier(probs: list[float], labels: list[float]) -> float:
    return sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(labels)


def _accuracy(probs: list[float], labels: list[float]) -> float:
    return sum(1 for p, y in zip(probs, labels) if (p >= 0.5) == bool(y)) / len(labels)


def _calibration_error(probs: list[float], labels: list[float], buckets: int = 10) -> float:
    grouped: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for p, y in zip(probs, labels):
        grouped[min(buckets - 1, int(p * buckets))].append((p, y))
    error = 0.0
    for rows in grouped.values():
        avg_p = sum(p for p, _ in rows) / len(rows)
        actual = sum(y for _, y in rows) / len(rows)
        error += (len(rows) / len(probs)) * abs(avg_p - actual)
    return error


def _mean(values: deque[int] | None) -> float:
    if not values:
        return 0.5
    return sum(values) / len(values)


def _sum_stats(store: dict, keys: Iterable) -> tuple[float, float]:
    games = wins = 0.0
    for key in keys:
        entry = store.get(key)
        if entry:
            games += entry[0]
            wins += entry[1]
    return games, wins


def _shrunk(stats: tuple[float, float], prior: float) -> float:
    games, wins = stats
    denom = games + prior
    return (wins + prior * 0.5) / denom if denom > 0 else 0.5
