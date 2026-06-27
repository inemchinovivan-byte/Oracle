from __future__ import annotations

from dataclasses import dataclass
from math import log
from typing import Any

from .config import ModelConfig
from .draft import hero_names_from_ids
from .features import weighted_win_rate
from .hero_stats import HeroStatsDataset
from .models import MatchRecord, ProMatchRecord, TeamProfile
from .predictor import PredictionInput, predict_match


@dataclass(frozen=True)
class BacktestPrediction:
    match_id: int
    start_time: int
    team_a_probability: float
    team_a_won: bool
    predicted_winner: str
    correct: bool
    team_a_history: int
    team_b_history: int
    team_a_name: str = ""
    team_b_name: str = ""
    team_a_draft: list[str] | None = None
    team_b_draft: list[str] | None = None
    team_a_draft_ids: list[int] | None = None
    team_b_draft_ids: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "start_time": self.start_time,
            "team_a": self.team_a_name,
            "team_b": self.team_b_name,
            "team_a_probability": self.team_a_probability,
            "team_a_won": self.team_a_won,
            "predicted_winner": self.predicted_winner,
            "correct": self.correct,
            "team_a_history": self.team_a_history,
            "team_b_history": self.team_b_history,
            "team_a_draft": self.team_a_draft or [],
            "team_b_draft": self.team_b_draft or [],
            "team_a_draft_ids": self.team_a_draft_ids or [],
            "team_b_draft_ids": self.team_b_draft_ids or [],
        }


@dataclass(frozen=True)
class BacktestResult:
    team_a_name: str
    team_b_name: str
    cases: list[BacktestPrediction]
    skipped: int

    @property
    def total(self) -> int:
        return len(self.cases)

    @property
    def accuracy(self) -> float:
        if not self.cases:
            return 0.0
        return sum(case.correct for case in self.cases) / len(self.cases)

    @property
    def brier_score(self) -> float:
        if not self.cases:
            return 0.0
        return sum((case.team_a_probability - float(case.team_a_won)) ** 2 for case in self.cases) / len(self.cases)

    @property
    def log_loss(self) -> float:
        if not self.cases:
            return 0.0
        return sum(_case_log_loss(case) for case in self.cases) / len(self.cases)

    @property
    def average_probability(self) -> float:
        if not self.cases:
            return 0.0
        return sum(case.team_a_probability for case in self.cases) / len(self.cases)

    @property
    def actual_team_a_win_rate(self) -> float:
        if not self.cases:
            return 0.0
        return sum(case.team_a_won for case in self.cases) / len(self.cases)

    @property
    def calibration_error(self) -> float:
        return calibration_error(self.cases)

    @property
    def confidence_bucket_accuracy(self) -> dict[str, dict[str, float | int]]:
        return confidence_bucket_accuracy(self.cases)

    @property
    def upset_rate(self) -> float:
        return upset_rate(self.cases)

    @property
    def favorite_overconfidence_rate(self) -> float:
        return favorite_overconfidence_rate(self.cases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "team_a": self.team_a_name,
            "team_b": self.team_b_name,
            "total": self.total,
            "skipped": self.skipped,
            "accuracy": self.accuracy,
            "brier_score": self.brier_score,
            "log_loss": self.log_loss,
            "calibration_error": self.calibration_error,
            "confidence_bucket_accuracy": self.confidence_bucket_accuracy,
            "upset_rate": self.upset_rate,
            "favorite_overconfidence_rate": self.favorite_overconfidence_rate,
            "average_probability": self.average_probability,
            "actual_team_a_win_rate": self.actual_team_a_win_rate,
            "cases": [case.to_dict() for case in self.cases],
        }


@dataclass(frozen=True)
class BacktestComparison:
    baseline: BacktestResult
    challenger: BacktestResult
    baseline_label: str = "without Elo"
    challenger_label: str = "with Elo"

    @property
    def accuracy_delta(self) -> float:
        return self.challenger.accuracy - self.baseline.accuracy

    @property
    def brier_delta(self) -> float:
        return self.challenger.brier_score - self.baseline.brier_score

    @property
    def log_loss_delta(self) -> float:
        return self.challenger.log_loss - self.baseline.log_loss

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_label": self.baseline_label,
            "challenger_label": self.challenger_label,
            "accuracy_delta": self.accuracy_delta,
            "brier_delta": self.brier_delta,
            "log_loss_delta": self.log_loss_delta,
            "baseline": self.baseline.to_dict(),
            "challenger": self.challenger.to_dict(),
        }


@dataclass(frozen=True)
class BacktestSweep:
    results: list[tuple[str, BacktestResult]]

    @property
    def ranked(self) -> list[tuple[str, BacktestResult]]:
        return sorted(self.results, key=lambda item: (item[1].log_loss, item[1].brier_score))

    def to_dict(self) -> dict[str, Any]:
        return {
            "results": [
                {
                    "label": label,
                    "total": result.total,
                    "skipped": result.skipped,
                    "accuracy": result.accuracy,
                    "brier_score": result.brier_score,
                    "log_loss": result.log_loss,
                }
                for label, result in self.ranked
            ]
        }


@dataclass(frozen=True)
class BaselineComparison:
    results: dict[str, BacktestResult]

    @property
    def ranked(self) -> list[tuple[str, BacktestResult]]:
        return sorted(self.results.items(), key=lambda item: (item[1].log_loss, item[1].brier_score))

    def to_dict(self) -> dict[str, Any]:
        return {
            "ranked": [
                {
                    "label": label,
                    "total": result.total,
                    "accuracy": result.accuracy,
                    "log_loss": result.log_loss,
                    "brier_score": result.brier_score,
                    "calibration_error": result.calibration_error,
                    "upset_rate": result.upset_rate,
                    "favorite_overconfidence_rate": result.favorite_overconfidence_rate,
                }
                for label, result in self.ranked
            ]
        }


def backtest_head_to_head(
    team_a: TeamProfile,
    team_b: TeamProfile,
    min_history: int = 3,
    max_cases: int | None = None,
    use_elo: bool = True,
    config: ModelConfig = ModelConfig.default(),
    hero_stats: HeroStatsDataset | None = None,
    match_details_by_id: dict[int, dict] | None = None,
) -> BacktestResult:
    direct_matches = _direct_matches(team_a, team_b.team_id)
    cases: list[BacktestPrediction] = []
    skipped = 0

    for target in direct_matches:
        prior_a = _prior_matches(team_a, target.start_time)
        prior_b = _prior_matches(team_b, target.start_time)
        if len(prior_a) < min_history or len(prior_b) < min_history:
            skipped += 1
            continue

        prediction = predict_match(
            PredictionInput(
                team_a=TeamProfile(team_id=team_a.team_id, name=team_a.name, matches=prior_a),
                team_b=TeamProfile(team_id=team_b.team_id, name=team_b.name, matches=prior_b),
                side_a="radiant" if target.radiant else "dire",
                use_elo=use_elo,
                config=config,
                hero_stats=hero_stats,
            )
        )
        predicted_a = prediction.team_a_probability >= 0.5
        cases.append(
            BacktestPrediction(
                match_id=target.match_id,
                start_time=target.start_time,
                team_a_probability=prediction.team_a_probability,
                team_a_won=target.won,
                predicted_winner=team_a.name if predicted_a else team_b.name,
                correct=predicted_a == target.won,
                team_a_history=len(prior_a),
                team_b_history=len(prior_b),
                team_a_name=team_a.name,
                team_b_name=team_b.name,
            )
        )
        if max_cases and len(cases) >= max_cases:
            break

    return BacktestResult(team_a_name=team_a.name, team_b_name=team_b.name, cases=cases, skipped=skipped)


def backtest_pro_matches(
    matches: list[ProMatchRecord],
    profiles_by_team_id: dict[int, TeamProfile],
    min_history: int = 10,
    max_cases: int | None = None,
    use_elo: bool = True,
    config: ModelConfig = ModelConfig.default(),
    hero_stats: HeroStatsDataset | None = None,
    match_details_by_id: dict[int, dict] | None = None,
) -> BacktestResult:
    cases: list[BacktestPrediction] = []
    skipped = 0

    for target in sorted(matches, key=lambda match: match.start_time):
        radiant_profile = profiles_by_team_id.get(target.radiant_team_id)
        dire_profile = profiles_by_team_id.get(target.dire_team_id)
        if radiant_profile is None or dire_profile is None:
            skipped += 1
            continue

        prior_radiant = _prior_matches(radiant_profile, target.start_time)
        prior_dire = _prior_matches(dire_profile, target.start_time)
        if len(prior_radiant) < min_history or len(prior_dire) < min_history:
            skipped += 1
            continue

        radiant_name = target.radiant_name or radiant_profile.name
        dire_name = target.dire_name or dire_profile.name
        radiant_draft, dire_draft, radiant_ids, dire_ids = _drafts_for_match(target.match_id, match_details_by_id)
        prediction = predict_match(
            PredictionInput(
                team_a=TeamProfile(
                    team_id=target.radiant_team_id,
                    name=radiant_name,
                    matches=prior_radiant,
                ),
                team_b=TeamProfile(
                    team_id=target.dire_team_id,
                    name=dire_name,
                    matches=prior_dire,
                ),
                side_a="radiant",
                use_elo=use_elo,
                config=config,
                hero_stats=hero_stats,
                draft_a=radiant_draft,
                draft_b=dire_draft,
                draft_a_ids=radiant_ids,
                draft_b_ids=dire_ids,
            )
        )
        predicted_radiant = prediction.team_a_probability >= 0.5
        cases.append(
            BacktestPrediction(
                match_id=target.match_id,
                start_time=target.start_time,
                team_a_probability=prediction.team_a_probability,
                team_a_won=target.radiant_win,
                predicted_winner=radiant_name if predicted_radiant else dire_name,
                correct=predicted_radiant == target.radiant_win,
                team_a_history=len(prior_radiant),
                team_b_history=len(prior_dire),
                team_a_name=radiant_name,
                team_b_name=dire_name,
                team_a_draft=radiant_draft,
                team_b_draft=dire_draft,
                team_a_draft_ids=radiant_ids,
                team_b_draft_ids=dire_ids,
            )
        )
        if max_cases and len(cases) >= max_cases:
            break

    return BacktestResult(team_a_name="Radiant", team_b_name="Dire", cases=cases, skipped=skipped)


def backtest_pro_matches_by_mode(
    matches: list[ProMatchRecord],
    profiles_by_team_id: dict[int, TeamProfile],
    *,
    min_history: int = 10,
    max_cases: int | None = None,
    config: ModelConfig = ModelConfig.default(),
    hero_stats: HeroStatsDataset | None = None,
    match_details_by_id: dict[int, dict] | None = None,
) -> dict[str, BacktestResult]:
    pre = backtest_pro_matches(
        matches,
        profiles_by_team_id,
        min_history=min_history,
        max_cases=max_cases,
        use_elo=True,
        config=config,
        hero_stats=None,
        match_details_by_id=None,
    )
    post = backtest_pro_matches(
        matches,
        profiles_by_team_id,
        min_history=min_history,
        max_cases=max_cases,
        use_elo=True,
        config=config,
        hero_stats=hero_stats,
        match_details_by_id=match_details_by_id,
    )
    draft_in_progress = _partial_draft_backtest(
        matches,
        profiles_by_team_id,
        min_history=min_history,
        max_cases=max_cases,
        config=config,
        hero_stats=hero_stats,
        match_details_by_id=match_details_by_id,
    )
    return {"pre_draft": pre, "draft_in_progress": draft_in_progress, "post_draft": post}


def compare_baselines_on_pro_matches(
    matches: list[ProMatchRecord],
    profiles_by_team_id: dict[int, TeamProfile],
    *,
    min_history: int = 10,
    max_cases: int | None = None,
    hero_stats: HeroStatsDataset | None = None,
    match_details_by_id: dict[int, dict] | None = None,
    market_probabilities_by_match_id: dict[int, float] | None = None,
) -> BaselineComparison:
    base_cases = _eligible_targets(matches, profiles_by_team_id, min_history, max_cases)
    results = {
        "Radiant baseline": _baseline_result("Radiant", base_cases, lambda _target, _a, _b: 0.53),
        "Recent form baseline": _baseline_result("Recent form", base_cases, _recent_form_probability),
        "Elo baseline": backtest_pro_matches(
            matches,
            profiles_by_team_id,
            min_history=min_history,
            max_cases=max_cases,
            use_elo=True,
            config=ModelConfig(weights={"team_strength": 1.0}, label="elo_only"),
            hero_stats=None,
            match_details_by_id=None,
        ),
        "heuristic pre-draft model": backtest_pro_matches(
            matches,
            profiles_by_team_id,
            min_history=min_history,
            max_cases=max_cases,
            use_elo=True,
            match_details_by_id=None,
        ),
        "heuristic post-draft model": backtest_pro_matches(
            matches,
            profiles_by_team_id,
            min_history=min_history,
            max_cases=max_cases,
            use_elo=True,
            hero_stats=hero_stats,
            match_details_by_id=match_details_by_id,
        ),
    }
    if market_probabilities_by_match_id:
        results["Market odds baseline"] = _baseline_result(
            "Market",
            base_cases,
            lambda target, _a, _b: market_probabilities_by_match_id.get(target.match_id, 0.5),
        )
    return BaselineComparison(results=results)


def write_backtest_report(
    mode_results: dict[str, BacktestResult],
    baseline_comparison: BaselineComparison | None,
    output_path: str = "backtest_report.md",
) -> None:
    lines = [
        "# Backtest Report",
        "",
        "Отчет проверяет pre-draft, draft-in-progress и post-draft режимы отдельно. Все расчеты должны использовать только историю до start_time целевого матча.",
        "",
        "## Общие результаты",
    ]
    for mode, result in mode_results.items():
        lines.extend(_result_section(mode, result))
    if baseline_comparison is not None:
        lines.extend(["", "## Baseline-сравнение", ""])
        for item in baseline_comparison.to_dict()["ranked"]:
            lines.append(
                f"- {item['label']}: accuracy {item['accuracy']:.3f}, log loss {item['log_loss']:.3f}, "
                f"Brier {item['brier_score']:.3f}, calibration error {item['calibration_error']:.3f}."
            )
    lines.extend(
        [
            "",
            "## Где модель переоценивает фаворитов",
            "- Смотри `favorite_overconfidence_rate`: высокий показатель значит, что фавориты с вероятностью 60%+ проигрывают слишком часто.",
            "",
            "## Где модель часто ошибается",
            "- Ошибки чаще ожидаемы при низком Data Quality, неполном драфте, неизвестных заменах и отсутствии market odds.",
            "",
            "## Где не хватает данных",
            "- Player comfort, team comfort, точные линии и внешний контекст должны иметь timestamp до start_time целевого матча.",
            "",
            "## Слабые признаки",
            "- Признаки с низкой доступностью или нейтральным вкладом в большинстве матчей нужно снижать по весу или пересобирать.",
            "",
            "## Рекомендации",
            "- Запускать backtest на большем time-split наборе.",
            "- Хранить snapshot каждого прогноза перед матчем.",
            "- Сравнивать heuristic, ML и market baseline по log loss и calibration error, а не только по accuracy.",
        ]
    )
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def compare_elo_on_pro_matches(
    matches: list[ProMatchRecord],
    profiles_by_team_id: dict[int, TeamProfile],
    min_history: int = 10,
    max_cases: int | None = None,
    config: ModelConfig = ModelConfig.default(),
    hero_stats: HeroStatsDataset | None = None,
    match_details_by_id: dict[int, dict] | None = None,
) -> BacktestComparison:
    without_elo = backtest_pro_matches(
        matches,
        profiles_by_team_id,
        min_history=min_history,
        max_cases=max_cases,
        use_elo=False,
        config=config,
        hero_stats=hero_stats,
        match_details_by_id=match_details_by_id,
    )
    with_elo = backtest_pro_matches(
        matches,
        profiles_by_team_id,
        min_history=min_history,
        max_cases=max_cases,
        use_elo=True,
        config=config,
        hero_stats=hero_stats,
        match_details_by_id=match_details_by_id,
    )
    return BacktestComparison(baseline=without_elo, challenger=with_elo)


def sweep_weight_configs_on_pro_matches(
    matches: list[ProMatchRecord],
    profiles_by_team_id: dict[int, TeamProfile],
    configs: list[ModelConfig],
    min_history: int = 10,
    max_cases: int | None = None,
    use_elo: bool = True,
    hero_stats: HeroStatsDataset | None = None,
    match_details_by_id: dict[int, dict] | None = None,
) -> BacktestSweep:
    results = [
        (
            config.label,
            backtest_pro_matches(
                matches,
                profiles_by_team_id,
                min_history=min_history,
                max_cases=max_cases,
                use_elo=use_elo,
                config=config,
                hero_stats=hero_stats,
                match_details_by_id=match_details_by_id,
            ),
        )
        for config in configs
    ]
    return BacktestSweep(results=results)


def _direct_matches(team: TeamProfile, opposing_team_id: int) -> list[MatchRecord]:
    matches = [match for match in team.matches if match.opposing_team_id == opposing_team_id and match.start_time > 0]
    return sorted(matches, key=lambda match: match.start_time)


def _prior_matches(team: TeamProfile, start_time: int) -> list[MatchRecord]:
    matches = [match for match in team.matches if 0 < match.start_time < start_time]
    return sorted(matches, key=lambda match: match.start_time, reverse=True)


def _case_log_loss(case: BacktestPrediction) -> float:
    probability = min(0.999, max(0.001, case.team_a_probability))
    if case.team_a_won:
        return -log(probability)
    return -log(1 - probability)


def calibration_error(cases: list[BacktestPrediction], bucket_size: float = 0.1) -> float:
    if not cases:
        return 0.0
    buckets: dict[int, list[BacktestPrediction]] = {}
    for case in cases:
        bucket = min(int(case.team_a_probability / bucket_size), int(1 / bucket_size) - 1)
        buckets.setdefault(bucket, []).append(case)
    error = 0.0
    for rows in buckets.values():
        avg_probability = sum(row.team_a_probability for row in rows) / len(rows)
        actual_rate = sum(row.team_a_won for row in rows) / len(rows)
        error += (len(rows) / len(cases)) * abs(avg_probability - actual_rate)
    return error


def confidence_bucket_accuracy(cases: list[BacktestPrediction]) -> dict[str, dict[str, float | int]]:
    buckets = {
        "50-55": [case for case in cases if 0.50 <= max(case.team_a_probability, 1 - case.team_a_probability) < 0.55],
        "55-60": [case for case in cases if 0.55 <= max(case.team_a_probability, 1 - case.team_a_probability) < 0.60],
        "60-65": [case for case in cases if 0.60 <= max(case.team_a_probability, 1 - case.team_a_probability) < 0.65],
        "65+": [case for case in cases if max(case.team_a_probability, 1 - case.team_a_probability) >= 0.65],
    }
    result: dict[str, dict[str, float | int]] = {}
    for label, rows in buckets.items():
        result[label] = {
            "count": len(rows),
            "accuracy": sum(row.correct for row in rows) / len(rows) if rows else 0.0,
            "average_confidence": sum(max(row.team_a_probability, 1 - row.team_a_probability) for row in rows) / len(rows) if rows else 0.0,
        }
    return result


def upset_rate(cases: list[BacktestPrediction]) -> float:
    if not cases:
        return 0.0
    return sum(not case.correct for case in cases) / len(cases)


def favorite_overconfidence_rate(cases: list[BacktestPrediction], threshold: float = 0.60) -> float:
    favorites = [case for case in cases if max(case.team_a_probability, 1 - case.team_a_probability) >= threshold]
    if not favorites:
        return 0.0
    return sum(not case.correct for case in favorites) / len(favorites)


def _eligible_targets(
    matches: list[ProMatchRecord],
    profiles_by_team_id: dict[int, TeamProfile],
    min_history: int,
    max_cases: int | None,
) -> list[tuple[ProMatchRecord, list[MatchRecord], list[MatchRecord]]]:
    rows: list[tuple[ProMatchRecord, list[MatchRecord], list[MatchRecord]]] = []
    for target in sorted(matches, key=lambda match: match.start_time):
        radiant_profile = profiles_by_team_id.get(target.radiant_team_id)
        dire_profile = profiles_by_team_id.get(target.dire_team_id)
        if radiant_profile is None or dire_profile is None:
            continue
        prior_radiant = _prior_matches(radiant_profile, target.start_time)
        prior_dire = _prior_matches(dire_profile, target.start_time)
        if len(prior_radiant) < min_history or len(prior_dire) < min_history:
            continue
        rows.append((target, prior_radiant, prior_dire))
        if max_cases and len(rows) >= max_cases:
            break
    return rows


def _baseline_result(
    label: str,
    rows: list[tuple[ProMatchRecord, list[MatchRecord], list[MatchRecord]]],
    probability_fn: Any,
) -> BacktestResult:
    cases: list[BacktestPrediction] = []
    for target, prior_radiant, prior_dire in rows:
        probability = max(0.001, min(0.999, float(probability_fn(target, prior_radiant, prior_dire))))
        predicted = probability >= 0.5
        cases.append(
            BacktestPrediction(
                match_id=target.match_id,
                start_time=target.start_time,
                team_a_probability=probability,
                team_a_won=target.radiant_win,
                predicted_winner=target.radiant_name if predicted else target.dire_name,
                correct=predicted == target.radiant_win,
                team_a_history=len(prior_radiant),
                team_b_history=len(prior_dire),
                team_a_name=target.radiant_name,
                team_b_name=target.dire_name,
            )
        )
    return BacktestResult(team_a_name=label, team_b_name="Dire", cases=cases, skipped=0)


def _recent_form_probability(target: ProMatchRecord, prior_radiant: list[MatchRecord], prior_dire: list[MatchRecord]) -> float:
    radiant = weighted_win_rate(prior_radiant)
    dire = weighted_win_rate(prior_dire)
    if radiant + dire <= 0:
        return 0.5
    return max(0.35, min(0.65, 0.5 + (radiant - dire) * 0.35))


def _partial_draft_backtest(
    matches: list[ProMatchRecord],
    profiles_by_team_id: dict[int, TeamProfile],
    *,
    min_history: int,
    max_cases: int | None,
    config: ModelConfig,
    hero_stats: HeroStatsDataset | None,
    match_details_by_id: dict[int, dict] | None,
) -> BacktestResult:
    cases: list[BacktestPrediction] = []
    skipped = 0
    for target in sorted(matches, key=lambda match: match.start_time):
        radiant_profile = profiles_by_team_id.get(target.radiant_team_id)
        dire_profile = profiles_by_team_id.get(target.dire_team_id)
        if radiant_profile is None or dire_profile is None:
            skipped += 1
            continue
        prior_radiant = _prior_matches(radiant_profile, target.start_time)
        prior_dire = _prior_matches(dire_profile, target.start_time)
        if len(prior_radiant) < min_history or len(prior_dire) < min_history:
            skipped += 1
            continue
        radiant_draft, dire_draft, radiant_ids, dire_ids = _drafts_for_match(target.match_id, match_details_by_id)
        if not radiant_draft and not dire_draft:
            skipped += 1
            continue
        partial_radiant = (radiant_draft or [])[:3]
        partial_dire = (dire_draft or [])[:3]
        prediction = predict_match(
            PredictionInput(
                team_a=TeamProfile(target.radiant_team_id, target.radiant_name, prior_radiant),
                team_b=TeamProfile(target.dire_team_id, target.dire_name, prior_dire),
                side_a="radiant",
                use_elo=True,
                config=config,
                hero_stats=hero_stats,
                draft_a=partial_radiant,
                draft_b=partial_dire,
                draft_a_ids=(radiant_ids or [])[:3],
                draft_b_ids=(dire_ids or [])[:3],
            )
        )
        predicted = prediction.team_a_probability >= 0.5
        cases.append(
            BacktestPrediction(
                match_id=target.match_id,
                start_time=target.start_time,
                team_a_probability=prediction.team_a_probability,
                team_a_won=target.radiant_win,
                predicted_winner=target.radiant_name if predicted else target.dire_name,
                correct=predicted == target.radiant_win,
                team_a_history=len(prior_radiant),
                team_b_history=len(prior_dire),
                team_a_name=target.radiant_name,
                team_b_name=target.dire_name,
                team_a_draft=partial_radiant,
                team_b_draft=partial_dire,
            )
        )
        if max_cases and len(cases) >= max_cases:
            break
    return BacktestResult(team_a_name="Radiant", team_b_name="Dire", cases=cases, skipped=skipped)


def _result_section(label: str, result: BacktestResult) -> list[str]:
    return [
        "",
        f"## {label}",
        f"- Матчей: {result.total}, пропущено: {result.skipped}.",
        f"- Accuracy: {result.accuracy:.3f}.",
        f"- Log loss: {result.log_loss:.3f}.",
        f"- Brier score: {result.brier_score:.3f}.",
        f"- Calibration error: {result.calibration_error:.3f}.",
        f"- Upset rate: {result.upset_rate:.3f}.",
        f"- Favorite overconfidence rate: {result.favorite_overconfidence_rate:.3f}.",
    ]


def _drafts_for_match(
    match_id: int,
    match_details_by_id: dict[int, dict] | None,
) -> tuple[list[str] | None, list[str] | None, list[int] | None, list[int] | None]:
    if not match_details_by_id:
        return None, None, None, None
    detail = match_details_by_id.get(match_id)
    if not detail:
        return None, None, None, None
    radiant_ids, dire_ids = _hero_ids_from_detail(detail)
    radiant_names = hero_names_from_ids(radiant_ids)
    dire_names = hero_names_from_ids(dire_ids)
    if not radiant_names and not dire_names and not radiant_ids and not dire_ids:
        return None, None, None, None
    return radiant_names, dire_names, radiant_ids, dire_ids


def _hero_ids_from_detail(detail: dict) -> tuple[list[int], list[int]]:
    players = detail.get("players")
    if not isinstance(players, list):
        return [], []
    radiant: list[int] = []
    dire: list[int] = []
    for player in players:
        if not isinstance(player, dict):
            continue
        hero_id = int(player.get("hero_id", 0) or 0)
        player_slot = int(player.get("player_slot", 0) or 0)
        if hero_id <= 0:
            continue
        if player_slot < 128:
            radiant.append(hero_id)
        else:
            dire.append(hero_id)
    return radiant, dire
