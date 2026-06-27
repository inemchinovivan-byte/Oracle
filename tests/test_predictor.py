import json
import os
import unittest
from tempfile import TemporaryDirectory

from oracle_dota.ai_analysis import (
    AIConfig,
    audit_prediction_data_with_ai,
    build_ai_input,
    check_ai_connection,
    criticize_forecast_with_ai,
    mask_api_key,
    run_ai_analysis,
    summarize_external_context_with_ai,
)
from oracle_dota.backtest import (
    backtest_head_to_head,
    backtest_pro_matches,
    backtest_pro_matches_by_mode,
    compare_baselines_on_pro_matches,
    compare_elo_on_pro_matches,
)
from oracle_dota.cli import parse_since_date
from oracle_dota.config import ModelConfig
from oracle_dota.context import market_odds_criterion, player_hero_comfort_criterion, roster_stability_criterion
from oracle_dota.data import demo_team_a, demo_team_b
from oracle_dota.data_quality import evaluate_data_quality
from oracle_dota.draft_analysis import (
    CounterpickAnalyzer,
    DraftState,
    HeroSynergyAnalyzer,
    LaneMatchupAnalyzer,
    WinConditionEngine,
    build_draft_breakdown,
)
from oracle_dota.draft import draft_criteria, hero_names_from_ids
from oracle_dota.external_context import ExternalContextItem, parse_external_context
from oracle_dota.hero_database import CounterCalculator, HeroStatBuilder, SynergyCalculator
from oracle_dota.leakage import filter_matches_before_target
from oracle_dota.market import MarketNormalizer, OddinOddsClient, TheOddsApiClient
from oracle_dota.modes import PredictionModeRouter
from oracle_dota.modeling import EnsembleModel, MarketBaselineModel, ModelComparator, ModelRegistry, ProductionModelManager, RecentFormBaselineModel, brier_score, expected_calibration_error
from oracle_dota.modeling.retraining import candidate_entry
from oracle_dota.model_router import route_prediction_model
from oracle_dota.hero_stats import HeroStatsDataset, build_hero_stats_dataset
from oracle_dota.models import MatchRecord, PlayerHeroPick, PredictionContext, ProMatchRecord, TeamProfile
from oracle_dota.opendota import OpenDotaClient
from oracle_dota.player_database import PlayerComfortCalculator
from oracle_dota.post_match_review import review_prediction_after_match
from oracle_dota.pro_database import MatchDeduplicator, MatchIngestionService, MatchNormalizer, MissingDataReporter, NormalizedPlayerInMatch, NormalizedProMatch, ProMatchDatabase, import_match_database_file, validate_normalized_match
from oracle_dota.pro_database.database import SourceStatus
from oracle_dota.pro_database.integrity_audit import DatabaseIntegrityAudit, SourceAgreementReport
from oracle_dota.pro_database.providers import OpenDotaProvider, normalize_opendota_match
from oracle_dota.pro_database.providers.http import HttpJsonClient, ProviderHttpConfig, ProviderHttpError
from oracle_dota.report_export import export_prediction_json, export_prediction_markdown
from oracle_dota.role_detection import RoleDetectionPipeline, RoleEvidence, manual_role_confirmation
from oracle_dota.source_connections import SourceConnectionCatalog, SourceConnectionManager, SourceCredentialStore, SourceHealthChecker, SourceHealthResult, mask_secret, normalize_credential_value, parse_oddin_credential, sanitize_text
from oracle_dota.services import load_current_matches, predict_from_payload, review_finished_match
from oracle_dota.services.matches import live_match_payload, pandascore_match_payload
from oracle_dota.services.prediction import (
    _hero_rows_from_recent_team_details,
    _merge_missing_hero_rows,
    _profile_from_recent_pro_matches,
    _recent_roster_account_ids_from_details,
)
from oracle_dota.services.review import infer_team_a_result
from oracle_dota.telegram_bot import OracleTelegramBot, TelegramBotConfig, format_matches, format_prediction_message, match_keyboard, matches_keyboard, prediction_payload_from_match
from oracle_dota.web_app import APP_HTML
from oracle_dota.ai_audit import run_ai_audit
from oracle_dota.backtesting import PredictionSnapshotStore, validate_backtest_sample
from oracle_dota.predictor import PredictionInput, predict_match
from oracle_dota.web_app import (
    _live_match_payload,
    _lineups_from_match_detail,
    _lineups_from_payload,
    _pandascore_match_payload,
)


class PredictorTests(unittest.TestCase):
    def test_prediction_probabilities_sum_to_one(self) -> None:
        prediction = predict_match(PredictionInput(team_a=demo_team_a(), team_b=demo_team_b()))

        self.assertGreater(prediction.team_a_probability, 0.0)
        self.assertLess(prediction.team_a_probability, 1.0)
        self.assertGreater(prediction.team_b_probability, 0.0)
        self.assertLess(prediction.team_b_probability, 1.0)
        self.assertEqual(round(prediction.team_a_probability + prediction.team_b_probability, 8), 1.0)

    def test_prediction_exposes_model_probability_quality_mode_and_leakage(self) -> None:
        prediction = predict_match(
            PredictionInput(
                team_a=demo_team_a(),
                team_b=demo_team_b(),
                context=PredictionContext(
                    target_match_id=999,
                    target_start_time=1_700_000_000,
                    prediction_timestamp=1_699_999_000,
                ),
            )
        )
        payload = prediction.to_dict()

        self.assertIn("model_probability", payload)
        self.assertIn("data_quality", payload)
        self.assertIn("prediction_mode", payload)
        self.assertIn("leakage_report", payload)
        self.assertGreater(payload["team_a_probability"], 0.0)

    def test_prediction_has_explainable_criteria(self) -> None:
        prediction = predict_match(PredictionInput(team_a=demo_team_a(), team_b=demo_team_b()))

        keys = {criterion.key for criterion in prediction.criteria}
        self.assertIn("team_strength", keys)
        self.assertIn("recent_form", keys)
        self.assertIn("head_to_head", keys)

    def test_filter_matches_excludes_target_match(self) -> None:
        matches = [
            MatchRecord(1, 10, "A", 20, "B", True, True, 2000, 100),
            MatchRecord(2, 10, "A", 21, "C", True, False, 2000, 90),
        ]

        filtered, report = filter_matches_before_target(matches, target_match_id=1)

        self.assertEqual([match.match_id for match in filtered], [2])
        self.assertTrue(report.excluded_target_match)

    def test_filter_matches_excludes_future_matches(self) -> None:
        matches = [
            MatchRecord(1, 10, "A", 20, "B", True, True, 2000, 100),
            MatchRecord(2, 10, "A", 21, "C", True, False, 2000, 120),
        ]

        filtered, report = filter_matches_before_target(matches, target_start_time=110)

        self.assertEqual([match.match_id for match in filtered], [1])
        self.assertEqual(report.excluded_future_matches_count, 1)

    def test_filter_without_target_time_warns_without_breaking(self) -> None:
        matches = [MatchRecord(1, 10, "A", 20, "B", True, True, 2000, 0)]

        filtered, report = filter_matches_before_target(matches)

        self.assertEqual(len(filtered), 1)
        self.assertFalse(report.leakage_check_passed)
        self.assertTrue(report.history_warnings)

    def test_data_quality_scores_good_and_bad_inputs(self) -> None:
        good_context = PredictionContext(
            target_match_id=999,
            target_start_time=1_800_000_100,
            prediction_timestamp=1_800_000_000,
            patch="7.36",
            side_assignment_known=True,
            draft_available=True,
            draft_complete=True,
            lineups_known=True,
            market_odds_available=True,
        )
        _filtered, good_report = filter_matches_before_target(demo_team_a().matches, target_start_time=1_800_000_100)
        good = evaluate_data_quality(
            demo_team_a(),
            demo_team_b(),
            good_context,
            [],
            good_report,
            hero_stats_available=True,
            prediction_mode="post_draft",
        )
        bad = evaluate_data_quality(
            TeamProfile(1, "Thin A", []),
            TeamProfile(2, "Thin B", []),
            PredictionContext(),
            [],
            None,
            hero_stats_available=False,
            prediction_mode="pre_draft",
        )

        self.assertGreaterEqual(good.score, 60)
        self.assertLess(bad.score, good.score)
        self.assertIn(bad.level, {"low", "critical"})

    def test_prediction_mode_router(self) -> None:
        router = PredictionModeRouter()

        self.assertEqual(router.resolve(PredictionContext()), "pre_draft")
        self.assertEqual(router.resolve(PredictionContext(draft_available=True, draft_complete=False)), "draft_in_progress")
        self.assertEqual(router.resolve(PredictionContext(draft_available=True, draft_complete=True)), "post_draft")

    def test_team_strength_criterion_is_available_with_history(self) -> None:
        prediction = predict_match(PredictionInput(team_a=demo_team_a(), team_b=demo_team_b()))
        team_strength = next(criterion for criterion in prediction.criteria if criterion.key == "team_strength")

        self.assertTrue(team_strength.available)
        self.assertNotEqual(team_strength.team_a_percent, 50.0)

    def test_prediction_can_disable_elo(self) -> None:
        prediction = predict_match(
            PredictionInput(team_a=demo_team_a(), team_b=demo_team_b(), use_elo=False)
        )

        keys = {criterion.key for criterion in prediction.criteria}
        self.assertNotIn("team_strength", keys)
        self.assertTrue(any("Elo" in note for note in prediction.notes))
        self.assertTrue(any("отключ" in note for note in prediction.notes))

    def test_prediction_applies_custom_weight_config(self) -> None:
        prediction = predict_match(
            PredictionInput(
                team_a=demo_team_a(),
                team_b=demo_team_b(),
                config=ModelConfig(weights={"recent_form": 0.01}, label="test"),
            )
        )
        recent_form = next(criterion for criterion in prediction.criteria if criterion.key == "recent_form")

        self.assertEqual(recent_form.weight, 0.01)

    def test_prediction_accepts_draft_features(self) -> None:
        prediction = predict_match(
            PredictionInput(
                team_a=demo_team_a(),
                team_b=demo_team_b(),
                draft_a=["Puck", "Luna", "Mars", "Lion", "Oracle"],
                draft_b=["Storm Spirit", "Sven", "Beastmaster", "Rubick", "Dazzle"],
            )
        )

        keys = {criterion.key for criterion in prediction.criteria}
        self.assertIn("draft_teamfight", keys)
        self.assertIn("draft_counters", keys)
        self.assertGreater(prediction.team_a_probability, 0.0)

    def test_prediction_accepts_hero_stats_features(self) -> None:
        dataset = HeroStatsDataset(
            matches_used=20,
            heroes={
                "13": {"games": 10, "wins": 7, "winrate": 0.7},
                "48": {"games": 10, "wins": 7, "winrate": 0.7},
                "129": {"games": 10, "wins": 7, "winrate": 0.7},
                "26": {"games": 10, "wins": 7, "winrate": 0.7},
                "111": {"games": 10, "wins": 7, "winrate": 0.7},
                "17": {"games": 10, "wins": 4, "winrate": 0.4},
                "18": {"games": 10, "wins": 4, "winrate": 0.4},
                "38": {"games": 10, "wins": 4, "winrate": 0.4},
                "86": {"games": 10, "wins": 4, "winrate": 0.4},
                "50": {"games": 10, "wins": 4, "winrate": 0.4},
            },
            pairs={},
            matchups={},
        )
        prediction = predict_match(
            PredictionInput(
                team_a=demo_team_a(),
                team_b=demo_team_b(),
                draft_a=["Puck", "Luna", "Mars", "Lion", "Oracle"],
                draft_b=["Storm Spirit", "Sven", "Beastmaster", "Rubick", "Dazzle"],
                hero_stats=dataset,
            )
        )

        keys = {criterion.key for criterion in prediction.criteria}
        self.assertIn("hero_stats_winrate", keys)

    def test_player_context_criteria(self) -> None:
        team_a = [PlayerHeroPick(1, "A", 13, "Puck"), PlayerHeroPick(2, "B", 48, "Luna")]
        team_b = [PlayerHeroPick(3, "C", 17, "Storm Spirit"), PlayerHeroPick(4, "D", 18, "Sven")]
        comfort = {
            1: [{"hero_id": 13, "games": 20, "win": 14}],
            2: [{"hero_id": 48, "games": 12, "win": 8}],
            3: [{"hero_id": 17, "games": 20, "win": 7}],
            4: [{"hero_id": 18, "games": 12, "win": 4}],
        }

        comfort_criterion = player_hero_comfort_criterion(team_a, team_b, comfort)
        roster_criterion = roster_stability_criterion(team_a, team_b, {1, 2, 9}, {3})
        odds_criterion = market_odds_criterion(1.80, 2.10)

        self.assertGreater(comfort_criterion.team_a_percent, comfort_criterion.team_b_percent)
        self.assertGreater(roster_criterion.team_a_percent, roster_criterion.team_b_percent)
        self.assertTrue(odds_criterion.available)

    def test_roster_stability_uses_recent_appearance_frequency(self) -> None:
        team_a = [
            PlayerHeroPick(1, "A", 13, "Puck"),
            PlayerHeroPick(2, "B", 48, "Luna"),
            PlayerHeroPick(3, "C", 129, "Mars"),
            PlayerHeroPick(4, "D", 26, "Lion"),
            PlayerHeroPick(5, "E", 111, "Oracle"),
        ]
        team_b = [
            PlayerHeroPick(6, "F", 17, "Storm Spirit"),
            PlayerHeroPick(7, "G", 18, "Sven"),
            PlayerHeroPick(8, "H", 38, "Beastmaster"),
            PlayerHeroPick(9, "I", 86, "Rubick"),
            PlayerHeroPick(10, "J", 50, "Dazzle"),
        ]

        stable = roster_stability_criterion(team_a, team_b, {1: 8, 2: 8, 3: 6, 4: 5, 5: 4}, {6: 1, 7: 1})

        self.assertTrue(stable.available)
        self.assertGreater(stable.team_a_percent, 90)
        self.assertLess(stable.team_b_percent, 35)
        self.assertIn("регулярных", stable.explanation)

    def test_draft_save_sustain_uses_dedicated_survivability_layers(self) -> None:
        criteria, _notes = draft_criteria(
            ["Oracle", "Omniknight", "Io", "Bristleback", "Medusa"],
            ["Lion", "Shadow Shaman", "Lina", "Sniper", "Drow Ranger"],
        )
        save = next(criterion for criterion in criteria if criterion.key == "draft_save_sustain")

        self.assertGreater(save.team_a_percent, save.team_b_percent)
        self.assertIn("прямые сейвы", save.explanation)
        self.assertIn("ключевые герои", save.explanation)

    def test_draft_counters_uses_weighted_matchup_matrix(self) -> None:
        criteria, _notes = draft_criteria(
            ["Axe", "Ancient Apparition", "Disruptor", "Lion", "Slardar"],
            ["Dazzle", "Storm Spirit", "Templar Assassin", "Morphling", "Puck"],
        )
        counters = next(criterion for criterion in criteria if criterion.key == "draft_counters")

        self.assertGreater(counters.team_a_percent, counters.team_b_percent)
        self.assertIn("Axe против Dazzle", counters.explanation)
        self.assertIn("конкретные пары", counters.explanation)

    def test_draft_state_detects_complete_and_incomplete_drafts(self) -> None:
        complete = DraftState.from_names(
            ["Puck", "Luna", "Mars", "Lion", "Oracle"],
            ["Storm Spirit", "Sven", "Axe", "Rubick", "Dazzle"],
        )
        incomplete = DraftState.from_names(["Puck"], ["Storm Spirit", "Sven"])

        self.assertTrue(complete.is_complete)
        self.assertEqual(complete.draft_stage, "complete")
        self.assertFalse(incomplete.is_complete)
        self.assertEqual(incomplete.draft_stage, "in_progress")

    def test_unknown_hero_and_flex_pick_do_not_break_draft_analysis(self) -> None:
        draft = DraftState.from_names(["Unknown Hero", "Tiny"], ["Storm Spirit"])

        self.assertIn("Unknown Hero", draft.possible_roles)
        self.assertIn("Tiny", draft.flex_picks)
        self.assertTrue(draft.warnings)

    def test_lane_synergy_counter_and_win_condition_analyzers_return_stable_structures(self) -> None:
        draft = DraftState.from_names(
            ["Puck", "Luna", "Mars", "Lion", "Oracle"],
            ["Storm Spirit", "Sven", "Axe", "Rubick", "Dazzle"],
        )
        lane = LaneMatchupAnalyzer().analyze(draft)
        synergy = HeroSynergyAnalyzer().analyze(draft.radiant_picks, draft.dire_picks)
        counters = CounterpickAnalyzer().analyze(draft.radiant_picks, draft.dire_picks)
        win = WinConditionEngine().analyze(draft.radiant_picks, draft.dire_picks)

        self.assertIn("safe_lane_result", lane.to_dict())
        self.assertIn("synergy_delta", synergy.to_dict())
        self.assertIn("counter_delta", counters.to_dict())
        self.assertTrue(win.team_a_win_condition)

    def test_draft_breakdown_returns_pre_post_probability_and_caps_delta(self) -> None:
        breakdown = build_draft_breakdown(
            ["Oracle", "Omniknight", "Io", "Medusa", "Luna"],
            ["Axe", "Ancient Apparition", "Disruptor", "Lion", "Slardar"],
            pre_draft_probability=0.55,
        )

        self.assertIn("pre_draft_probability", breakdown)
        self.assertIn("post_draft_probability", breakdown)
        self.assertLessEqual(abs(breakdown["draft_probability_delta"]), 0.12)
        self.assertIn("lane_breakdown", breakdown)
        self.assertIn("win_conditions", breakdown)

    def test_prediction_includes_draft_breakdown_for_post_draft(self) -> None:
        prediction = predict_match(
            PredictionInput(
                team_a=demo_team_a(),
                team_b=demo_team_b(),
                side_a="radiant",
                draft_a=["Puck", "Luna", "Mars", "Lion", "Oracle"],
                draft_b=["Storm Spirit", "Sven", "Axe", "Rubick", "Dazzle"],
                context=PredictionContext(draft_available=True, draft_complete=True),
            )
        )

        self.assertIsNotNone(prediction.draft_breakdown)
        assert prediction.draft_breakdown is not None
        self.assertIn("post_draft_probability", prediction.draft_breakdown)

    def test_unavailable_draft_criteria_only_reduce_confidence(self) -> None:
        baseline = predict_match(PredictionInput(team_a=demo_team_a(), team_b=demo_team_b()))
        partial = predict_match(
            PredictionInput(
                team_a=demo_team_a(),
                team_b=demo_team_b(),
                draft_a=["Puck"],
                draft_b=["UnknownHero"],
            )
        )

        unavailable_draft_contributions = [
            criterion.contribution
            for criterion in partial.criteria
            if criterion.key.startswith("draft_") and not criterion.available
        ]
        self.assertTrue(unavailable_draft_contributions)
        self.assertTrue(all(contribution == 0.0 for contribution in unavailable_draft_contributions))
        self.assertLess(
            abs(partial.team_a_probability - 0.5),
            abs(baseline.team_a_probability - 0.5),
        )

    def test_backtest_uses_prior_history(self) -> None:
        result = backtest_head_to_head(demo_team_a(), demo_team_b(), min_history=1)

        self.assertEqual(result.total, 1)
        self.assertGreaterEqual(result.skipped, 1)
        self.assertGreater(result.cases[0].team_a_history, 0)
        self.assertGreater(result.cases[0].team_b_history, 0)
        self.assertGreaterEqual(result.brier_score, 0.0)

    def test_pro_backtest_uses_radiant_and_dire_histories(self) -> None:
        team_a = demo_team_a()
        team_b = demo_team_b()
        target = ProMatchRecord(
            match_id=9999,
            radiant_team_id=team_a.team_id,
            dire_team_id=team_b.team_id,
            radiant_name=team_a.name,
            dire_name=team_b.name,
            radiant_win=True,
            duration_seconds=2400,
            start_time=1_800_001_001,
        )

        result = backtest_pro_matches(
            [target],
            {team_a.team_id: team_a, team_b.team_id: team_b},
            min_history=1,
        )

        self.assertEqual(result.total, 1)
        self.assertEqual(result.cases[0].team_a_name, team_a.name)
        self.assertEqual(result.cases[0].team_b_name, team_b.name)

    def test_pro_backtest_can_include_real_drafts(self) -> None:
        team_a = demo_team_a()
        team_b = demo_team_b()
        target = ProMatchRecord(
            match_id=9999,
            radiant_team_id=team_a.team_id,
            dire_team_id=team_b.team_id,
            radiant_name=team_a.name,
            dire_name=team_b.name,
            radiant_win=True,
            duration_seconds=2400,
            start_time=1_800_001_001,
        )
        detail = {
            "players": [
                {"hero_id": 13, "player_slot": 0},
                {"hero_id": 48, "player_slot": 1},
                {"hero_id": 129, "player_slot": 2},
                {"hero_id": 26, "player_slot": 3},
                {"hero_id": 111, "player_slot": 4},
                {"hero_id": 17, "player_slot": 128},
                {"hero_id": 18, "player_slot": 129},
                {"hero_id": 38, "player_slot": 130},
                {"hero_id": 86, "player_slot": 131},
                {"hero_id": 50, "player_slot": 132},
            ]
        }

        result = backtest_pro_matches(
            [target],
            {team_a.team_id: team_a, team_b.team_id: team_b},
            min_history=1,
            match_details_by_id={target.match_id: detail},
        )

        self.assertEqual(result.cases[0].team_a_draft, ["Puck", "Luna", "Mars", "Lion", "Oracle"])
        self.assertEqual(result.cases[0].team_b_draft, ["Storm Spirit", "Sven", "Beastmaster", "Rubick", "Dazzle"])

    def test_hero_registry_resolves_full_draft_ids(self) -> None:
        names = hero_names_from_ids([145, 99, 123, 3, 17, 83, 96, 105, 155])

        self.assertEqual(
            names,
            [
                "Kez",
                "Bristleback",
                "Hoodwink",
                "Bane",
                "Storm Spirit",
                "Treant Protector",
                "Centaur Warrunner",
                "Techies",
                "Largo",
            ],
        )

    def test_compare_elo_returns_metric_deltas(self) -> None:
        team_a = demo_team_a()
        team_b = demo_team_b()
        target = ProMatchRecord(
            match_id=9999,
            radiant_team_id=team_a.team_id,
            dire_team_id=team_b.team_id,
            radiant_name=team_a.name,
            dire_name=team_b.name,
            radiant_win=True,
            duration_seconds=2400,
            start_time=1_800_001_001,
        )

        comparison = compare_elo_on_pro_matches(
            [target],
            {team_a.team_id: team_a, team_b.team_id: team_b},
            min_history=1,
        )

        self.assertEqual(comparison.baseline.total, comparison.challenger.total)
        self.assertIn("brier_delta", comparison.to_dict())

    def test_backtest_modes_baselines_and_metrics(self) -> None:
        team_a = demo_team_a()
        team_b = demo_team_b()
        target = ProMatchRecord(
            match_id=9999,
            radiant_team_id=team_a.team_id,
            dire_team_id=team_b.team_id,
            radiant_name=team_a.name,
            dire_name=team_b.name,
            radiant_win=True,
            duration_seconds=2400,
            start_time=1_800_001_001,
        )
        detail = {
            "players": [
                {"hero_id": 13, "player_slot": 0},
                {"hero_id": 48, "player_slot": 1},
                {"hero_id": 129, "player_slot": 2},
                {"hero_id": 26, "player_slot": 3},
                {"hero_id": 111, "player_slot": 4},
                {"hero_id": 17, "player_slot": 128},
                {"hero_id": 18, "player_slot": 129},
                {"hero_id": 38, "player_slot": 130},
                {"hero_id": 86, "player_slot": 131},
                {"hero_id": 50, "player_slot": 132},
            ]
        }

        modes = backtest_pro_matches_by_mode(
            [target],
            {team_a.team_id: team_a, team_b.team_id: team_b},
            min_history=1,
            match_details_by_id={target.match_id: detail},
        )
        comparison = compare_baselines_on_pro_matches(
            [target],
            {team_a.team_id: team_a, team_b.team_id: team_b},
            min_history=1,
            match_details_by_id={target.match_id: detail},
        )

        self.assertIn("pre_draft", modes)
        self.assertIn("post_draft", modes)
        self.assertIn("calibration_error", modes["pre_draft"].to_dict())
        self.assertIn("confidence_bucket_accuracy", modes["post_draft"].to_dict())
        self.assertIn("Radiant baseline", comparison.results)
        self.assertIn("heuristic post-draft model", comparison.results)

    def test_ml_fallback_when_model_missing(self) -> None:
        decision = route_prediction_model(0.57, {"a": 1.0, "b": 2.0, "c": 3.0})

        self.assertEqual(decision.source, "heuristic")
        self.assertFalse(decision.ml_result.used_ml)
        self.assertEqual(decision.probability, 0.57)

    def test_ai_roles_do_not_change_probability_and_survive_without_key(self) -> None:
        prediction = predict_match(PredictionInput(team_a=demo_team_a(), team_b=demo_team_b()))
        payload = prediction.to_dict()
        ai_input = build_ai_input(payload)
        result = run_ai_analysis(ai_input, AIConfig(enabled=False, mock_mode=True))

        self.assertFalse(result.enabled)
        self.assertEqual(payload["team_a_probability"], prediction.team_a_probability)
        self.assertIn("не гарантия", result.summary)
        self.assertTrue(result.forecast_risks["top_reasons_model_can_be_wrong"])

    def test_ai_data_auditor_draft_external_and_critic_structures(self) -> None:
        prediction = predict_match(PredictionInput(team_a=TeamProfile(1, "A", []), team_b=TeamProfile(2, "B", [])))
        ai_input = build_ai_input(prediction.to_dict())

        audit = audit_prediction_data_with_ai(ai_input)
        external = summarize_external_context_with_ai(ai_input)
        critic = criticize_forecast_with_ai(ai_input)

        self.assertIn(audit["reliability_level"], {"critical", "low", "medium", "high"})
        self.assertEqual(external, "Подтвержденный внешний контекст не найден.")
        self.assertIn("risk_level", critic)
        self.assertIn("scenario_where_underdog_wins", critic)

    def test_ai_external_context_uses_sources_only(self) -> None:
        items = parse_external_context(
            [
                {"summary": "standin rumor without source"},
                {
                    "source_name": "Official",
                    "source_url": "https://example.test/post",
                    "team": "A",
                    "context_type": "standin",
                    "summary": "Команда подтвердила замену.",
                },
            ]
        )

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].source_name, "Official")

    def test_post_match_review_returns_stable_structure(self) -> None:
        prediction = predict_match(PredictionInput(team_a=demo_team_a(), team_b=demo_team_b()))
        review = review_prediction_after_match(prediction.to_dict(), {"team_a_won": True}, {})

        self.assertIn("correct", review)
        self.assertTrue(review["snapshot_used"])
        self.assertIn("model_improvements", review)
        self.assertIn("timeline_diagnosis", review)
        self.assertIn("learning_signal", review)

    def test_post_match_review_finds_timeline_swing_and_learning_signal(self) -> None:
        prediction = predict_match(PredictionInput(team_a=demo_team_a(), team_b=demo_team_b())).to_dict()
        prediction["team_a_probability"] = 0.68
        prediction["team_b_probability"] = 0.32
        prediction["team_a_side"] = "radiant"
        prediction["prediction_context"] = {"team_a_id": 1, "radiant_team_id": 1, "dire_team_id": 2}
        details = {
            "radiant_win": False,
            "radiant_gold_adv": [0, 800, 1800, 2600, 3200, 4200, 3000, 1000, -1500, -3600, -5200],
            "radiant_xp_adv": [0, 400, 900, 1300, 1600, 1900, 1200, 300, -900, -1800, -2600],
            "objectives": [{"time": 550, "type": "CHAT_MESSAGE_AEGIS", "team": 3}],
            "teamfights": [{"start": 500, "players": [{"player_slot": 0, "deaths": 3}, {"player_slot": 128, "deaths": 0}]}],
        }

        review = review_prediction_after_match(prediction, {"team_a_won": False}, details)

        self.assertFalse(review["correct"])
        self.assertTrue(review["timeline_diagnosis"]["turning_points"])
        self.assertIn(review["learning_signal"]["signal"], {"live_feature_candidate", "strong_recalibration_candidate"})
        self.assertTrue(review["can_improve_future_forecasts"])

    def test_post_match_review_endpoint_payload_uses_supplied_details(self) -> None:
        prediction = predict_match(PredictionInput(team_a=demo_team_a(), team_b=demo_team_b())).to_dict()
        prediction["team_a_side"] = "radiant"
        payload = {
            "prediction": prediction,
            "actual_result": {"team_a_won": False},
            "match_details": {"radiant_win": False, "radiant_gold_adv": [0, 2500, -2500, -6000]},
        }

        result = review_finished_match(payload)

        self.assertIn("review", result)
        self.assertIn("learning_signal", result["review"])

        self.assertFalse(infer_team_a_result({"team_a_side": "radiant"}, {}, {"radiant_win": False}))

    def test_env_example_and_gitignore_cover_ai_key(self) -> None:
        with open(".env.example", "r", encoding="utf-8") as handle:
            env_example = handle.read()
        with open(".gitignore", "r", encoding="utf-8") as handle:
            gitignore = handle.read()

        self.assertIn("AI_ENABLED=true", env_example)
        self.assertIn("AI_PROVIDER=openai", env_example)
        self.assertIn("AI_MODEL=gpt-5.5", env_example)
        self.assertIn("AI_MODEL_PREMIUM=gpt-5.5-pro", env_example)
        self.assertIn("AI_API_KEY=ВСТАВЬ_СЮДА_СВОЙ_API_КЛЮЧ", env_example)
        self.assertIn(".env", gitignore)

    def test_check_ai_connection_without_key_is_safe(self) -> None:
        status = check_ai_connection(AIConfig(enabled=False, provider="openai", model="gpt-5.5", api_key="", mock_mode=True))

        self.assertFalse(status["connected"])
        self.assertIn("API-ключ не указан", status["message"])

    def test_api_key_is_masked_and_not_exported(self) -> None:
        prediction = predict_match(PredictionInput(team_a=demo_team_a(), team_b=demo_team_b())).to_dict()
        prediction["ai_analysis"] = {"ai_status": {"masked_key": mask_api_key("sk-test-secret-abcd")}, "api_key": "sk-test-secret-abcd"}

        markdown = export_prediction_markdown(prediction)
        payload = export_prediction_json(prediction)

        self.assertEqual(mask_api_key("sk-test-secret-abcd"), "sk-...abcd")
        self.assertNotIn("sk-test-secret-abcd", markdown)
        self.assertNotIn("sk-test-secret-abcd", payload)

    def test_web_interface_contains_ai_settings_quality_mode_and_export(self) -> None:
        self.assertIn("Prediction Summary", APP_HTML)
        self.assertIn("Win Probability", APP_HTML)
        self.assertIn("Data Quality Score", APP_HTML)
        self.assertIn("prediction_mode", APP_HTML)
        self.assertIn("Настройки ИИ", APP_HTML)
        self.assertIn('type="password"', APP_HTML)
        self.assertIn("Pre-draft vs Post-draft", APP_HTML)
        self.assertIn("Разбор после матча", APP_HTML)
        self.assertIn("/api/post-match-review", APP_HTML)
        self.assertIn("Экспорт Markdown", APP_HTML)
        self.assertIn("Подтвержденный внешний контекст не найден", APP_HTML)

    def test_export_markdown_and_json_work(self) -> None:
        prediction = predict_match(
            PredictionInput(
                team_a=demo_team_a(),
                team_b=demo_team_b(),
                draft_a=["Puck"],
                draft_b=["Storm Spirit"],
            )
        ).to_dict()

        markdown = export_prediction_markdown(prediction)
        payload = json.loads(export_prediction_json(prediction))

        self.assertIn("Oracle Dota Report", markdown)
        self.assertIn("Pre-draft vs Post-draft", markdown)
        self.assertEqual(payload["team_a"], prediction["team_a"])

    def test_pro_database_normalizes_deduplicates_and_reports_status(self) -> None:
        raw = {
            "match_id": 1,
            "start_time": 1_800_000_000,
            "radiant_team_id": 10,
            "dire_team_id": 20,
            "radiant_win": True,
            "players": [
                *[{"account_id": i, "hero_id": i, "team_id": 10} for i in range(1, 6)],
                *[{"account_id": i, "hero_id": i, "team_id": 20} for i in range(6, 11)],
            ],
        }
        match = MatchNormalizer().normalize(raw, "unit_test")
        deduped = MatchDeduplicator().deduplicate([match, match])

        self.assertEqual(len(deduped), 1)
        self.assertTrue(match.eligible_for_training)
        self.assertEqual(match.winner_team_id, 10)

        with TemporaryDirectory() as directory:
            database = ProMatchDatabase(directory)
            database.add_raw("unit_test", raw)
            status = database.status()

        self.assertEqual(status["total_matches"], 1)
        self.assertIn("База не достигла", " ".join(status["warnings"]))

    def test_missing_data_report_explains_excluded_match(self) -> None:
        match = NormalizedProMatch(match_id=1, source_ids={"unit_test": "1"}, start_time=None, training_exclusion_reasons=["нет полного финального драфта"])
        report = MissingDataReporter().report_match(match)

        self.assertTrue(report)
        self.assertTrue(report[0]["should_exclude_feature"])

    def test_role_detection_requires_confirmation_before_lane_usage(self) -> None:
        pick = PlayerHeroPick(1, "Player", 13, "Puck")
        weak = RoleDetectionPipeline(historical_evidence={(1, 13): RoleEvidence("mid", "midlane", 0.6, "history")}).detect([pick])[0]
        confirmed = manual_role_confirmation(weak, "mid", "midlane")

        self.assertFalse(weak.can_use_for_lane_matchup)
        self.assertTrue(weak.requires_manual_confirmation)
        self.assertTrue(confirmed.can_use_for_lane_matchup)

    def test_hero_synergy_counter_and_comfort_refuse_small_samples(self) -> None:
        player_a = NormalizedPlayerInMatch(1, "A", 10, "A", 13, "Puck")
        player_b = NormalizedPlayerInMatch(2, "B", 10, "A", 48, "Luna")
        player_c = NormalizedPlayerInMatch(3, "C", 20, "B", 17, "Storm")
        match = NormalizedProMatch(
            match_id=1,
            source_ids={"unit_test": "1"},
            start_time=1,
            radiant_team_id=10,
            dire_team_id=20,
            winner_team_id=10,
            players=[player_a, player_b, player_c],
        )

        hero = HeroStatBuilder().hero_winrate([match], 13)
        synergy = SynergyCalculator().pair_synergy([match], 13, 48)
        counter = CounterCalculator().counter([match], 13, 17)
        lane = CounterCalculator().lane_matchup(False, 100, 0.6)
        comfort = PlayerComfortCalculator().calculate([match], 1, 13)

        self.assertFalse(hero.can_use_in_model)
        self.assertFalse(synergy.can_use_in_model)
        self.assertFalse(counter.can_use_in_model)
        self.assertFalse(lane.can_use_in_model)
        self.assertIsNone(comfort.comfort_score)

    def test_market_baseline_does_not_impute_missing_market(self) -> None:
        market = MarketNormalizer().normalize(1, "A", "B", [])
        baseline = MarketBaselineModel().predict(market.no_vig_probability_a)

        self.assertIsNone(market.no_vig_probability_a)
        self.assertFalse(baseline.available)
        self.assertIsNone(baseline.probability_a)

    def test_market_margin_removal_and_calibration_metrics(self) -> None:
        market = MarketNormalizer().normalize(1, "A", "B", [{"bookmaker": "x", "odds_a": 2.0, "odds_b": 2.0}])

        self.assertAlmostEqual(market.no_vig_probability_a or 0, 0.5)
        self.assertGreaterEqual(brier_score([0.6, 0.4], [True, False]), 0.0)
        self.assertGreaterEqual(expected_calibration_error([0.6, 0.4], [True, False]), 0.0)

    def test_the_odds_api_client_matches_dota_event_and_normalizes_market(self) -> None:
        def transport(url, headers, body, timeout):
            if "/sports/?" in url:
                return [{"key": "esports_dota2", "title": "Dota 2", "group": "Esports", "active": True}]
            self.assertIn("/sports/esports_dota2/odds/", url)
            return [
                {
                    "home_team": "Natus Vincere",
                    "away_team": "MOUZ",
                    "bookmakers": [
                        {
                            "key": "book-a",
                            "title": "Book A",
                            "markets": [
                                {
                                    "key": "h2h",
                                    "outcomes": [
                                        {"name": "Natus Vincere", "price": 1.8},
                                        {"name": "MOUZ", "price": 2.1},
                                    ],
                                }
                            ],
                        },
                        {
                            "key": "book-b",
                            "title": "Book B",
                            "markets": [
                                {
                                    "key": "h2h",
                                    "outcomes": [
                                        {"name": "NaVi", "price": 1.85},
                                        {"name": "MOUZ Esports", "price": 2.05},
                                    ],
                                }
                            ],
                        },
                    ],
                }
            ]

        client = TheOddsApiClient("test-key", http=HttpJsonClient(ProviderHttpConfig(retries=1), transport=transport))
        snapshot = client.snapshot_for_match(123, "Natus Vincere", "MOUZ")

        self.assertIsNotNone(snapshot)
        assert snapshot is not None
        self.assertEqual(snapshot.bookmaker_count, 2)
        self.assertAlmostEqual((snapshot.no_vig_probability_a or 0) + (snapshot.no_vig_probability_b or 0), 1.0, places=6)
        self.assertGreater(snapshot.no_vig_probability_a or 0, snapshot.no_vig_probability_b or 0)

    def test_the_odds_api_client_returns_none_when_dota_market_is_absent(self) -> None:
        def transport(url, headers, body, timeout):
            if "/sports/?" in url:
                return [{"key": "soccer_epl", "title": "EPL", "group": "Soccer", "active": True}]
            raise AssertionError("Dota odds endpoint should not be called when sports list has no Dota.")

        client = TheOddsApiClient("test-key", http=HttpJsonClient(ProviderHttpConfig(retries=1), transport=transport))

        self.assertIsNone(client.dota_sport_key())
        self.assertEqual(client.fetch_dota_odds(), [])
        self.assertIsNone(client.snapshot_for_match(123, "A", "B"))

    def test_oddin_client_normalizes_configured_feed(self) -> None:
        def transport(url, headers, body, timeout):
            self.assertEqual(url, "https://feed.example.test/dota2/odds")
            self.assertEqual(headers.get("Authorization"), "Bearer oddin-token")
            return {
                "events": [
                    {
                        "home": "Natus Vincere",
                        "away": "MOUZ",
                        "markets": [
                            {
                                "provider": "Oddin prematch",
                                "outcomes": [
                                    {"name": "NaVi", "odds": 1.7},
                                    {"name": "MOUZ Esports", "odds": 2.2},
                                ],
                            }
                        ],
                    }
                ]
            }

        client = OddinOddsClient("oddin-token", "https://feed.example.test/dota2/odds", http=HttpJsonClient(ProviderHttpConfig(retries=1), transport=transport))
        snapshot = client.snapshot_for_match(123, "Natus Vincere", "MOUZ")

        self.assertIsNotNone(snapshot)
        assert snapshot is not None
        self.assertEqual(snapshot.provider, "Oddin.gg")
        self.assertEqual(snapshot.bookmaker_count, 1)
        self.assertGreater(snapshot.no_vig_probability_a or 0, snapshot.no_vig_probability_b or 0)

    def test_ensemble_reports_missing_market_and_excluded_features(self) -> None:
        result = EnsembleModel().combine(
            heuristic_probability=0.56,
            ml_probability=None,
            calibrated_probability=None,
            market_probability=None,
            data_quality_score=45,
            missing_data_report=[{"severity": "critical", "missing_field": "roles"}],
        )

        self.assertIn("market_probability", result.excluded_features)
        self.assertEqual(result.confidence, "низкая")

    def test_controlled_retraining_does_not_promote_unapproved_candidate(self) -> None:
        current = candidate_entry("current", {"log_loss": 0.60, "brier_score": 0.20, "calibration_error": 0.05, "coverage": 0.9}, 10_000)
        current = type(current)(**{**current.to_dict(), "status": "production"})
        bad = candidate_entry("bad", {"log_loss": 0.70, "brier_score": 0.22, "calibration_error": 0.08, "coverage": 0.9}, 12_000)
        decision = ModelComparator().decide(current, bad)

        with TemporaryDirectory() as directory:
            registry = ModelRegistry(f"{directory}/registry.json")
            registry.add(current)
            manager = ProductionModelManager(registry)
            promoted = manager.promote(bad)

        self.assertEqual(decision, "rejected")
        self.assertFalse(promoted)

    def test_snapshot_and_ai_audit_mock_do_not_leak_key(self) -> None:
        with TemporaryDirectory() as directory:
            path = PredictionSnapshotStore(directory).save(1, {"team_a_probability": 0.55, "api_key": "sk-secret"})
            with open(path, "r", encoding="utf-8") as handle:
                payload = handle.read()
        audit = run_ai_audit({"data_quality_score": 40, "missing_data_report": [{"missing_field": "market"}]})

        self.assertNotIn("sk-secret", payload)
        self.assertFalse(audit.used_openai_api)
        self.assertEqual(audit.verdict, "use_with_caution")

    def test_backtest_warns_on_small_database_and_ui_shows_database_status(self) -> None:
        warning = validate_backtest_sample(999)

        self.assertTrue(warning.warnings)
        self.assertIn("База pro-матчей", APP_HTML)
        self.assertIn("updateDatabase", APP_HTML)

    def test_opendota_provider_fetches_details_with_mock_transport_and_no_role_guessing(self) -> None:
        calls: dict[str, int] = {}

        def transport(url, headers, body, timeout):
            calls[url] = calls.get(url, 0) + 1
            if url.endswith("/proMatches"):
                return [{"match_id": 100, "radiant_team_id": 1, "dire_team_id": 2, "start_time": 10}]
            if url.endswith("/matches/100"):
                return {
                    "match_id": 100,
                    "start_time": 10,
                    "radiant_team_id": 1,
                    "dire_team_id": 2,
                    "radiant_win": True,
                    "players": [
                        {"account_id": 1, "hero_id": 13, "player_slot": 0},
                        {"account_id": 2, "hero_id": 17, "player_slot": 128},
                    ],
                }
            return {}

        provider = OpenDotaProvider(http=HttpJsonClient(ProviderHttpConfig(retries=1), transport=transport))
        result = provider.fetch_matches_until_target_count(1)

        self.assertEqual(result["progress"]["загружено_деталей"], 1)
        self.assertEqual(result["matches"][0]["players"][0]["role"], "")
        self.assertEqual(calls[f"{provider.base_url}/matches/100"], 1)

    def test_opendota_provider_retries_api_error(self) -> None:
        attempts = {"count": 0}

        def transport(url, headers, body, timeout):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise ProviderHttpError("HTTP 522", status_code=522)
            return []

        provider = OpenDotaProvider(http=HttpJsonClient(ProviderHttpConfig(retries=2, backoff_seconds=0), transport=transport))
        rows = provider.fetch_recent_pro_matches(1)

        self.assertEqual(rows, [])
        self.assertEqual(attempts["count"], 2)

    def test_http_client_preserves_status_code_after_retries(self) -> None:
        def transport(url, headers, body, timeout):
            raise ProviderHttpError("rate limit", status_code=429)

        client = HttpJsonClient(ProviderHttpConfig(retries=2, backoff_seconds=0), transport=transport)

        with self.assertRaises(ProviderHttpError) as context:
            client.get("https://example.test")

        self.assertEqual(context.exception.status_code, 429)

    def test_database_ingestion_deduplicates_opendota_rows_and_reports_missing_data(self) -> None:
        raw = normalize_opendota_match(
            {
                "match_id": 101,
                "start_time": 10,
                "radiant_team_id": 1,
                "dire_team_id": 2,
                "radiant_win": True,
                "players": [{"account_id": 1, "hero_id": 13, "player_slot": 0}],
            }
        )
        with TemporaryDirectory() as directory:
            database = ProMatchDatabase(directory)
            first = database.add_raw("opendota", raw)
            second = database.add_raw("opendota", raw)
            match = database.matches()[0]
            missing = MissingDataReporter().report_match(match)

        self.assertTrue(first["saved"])
        self.assertTrue(second["duplicate"])
        self.assertFalse(match.eligible_for_training)
        self.assertTrue(missing)

    def test_normalized_match_validation_winner_draft_and_training_rules(self) -> None:
        players = [
            {"account_id": index, "hero_id": index, "team_id": 1 if index <= 5 else 2, "role": "core", "role_confidence": 0.8, "lane": "midlane", "lane_confidence": 0.8}
            for index in range(1, 11)
        ]
        normalizer = MatchNormalizer()
        radiant = normalizer.normalize({"match_id": 301, "start_time": 100, "radiant_team_id": 1, "dire_team_id": 2, "radiant_win": True, "players": players}, "unit")
        dire = normalizer.normalize({"match_id": 302, "start_time": 100, "radiant_team_id": 1, "dire_team_id": 2, "radiant_win": False, "players": players}, "unit")
        invalid_winner = NormalizedProMatch.from_dict({**radiant.to_dict(), "winner_team_id": 99})
        duplicate_draft = NormalizedProMatch.from_dict({**radiant.to_dict(), "final_draft": {"radiant": [1, 2, 3, 4, 5], "dire": [5, 6, 7, 8, 9]}})
        no_patch = validate_normalized_match(radiant)

        self.assertEqual(radiant.winner_team_id, 1)
        self.assertEqual(dire.winner_team_id, 2)
        self.assertTrue(radiant.is_valid_for_training)
        self.assertIn("missing patch", no_patch.warnings)
        self.assertIn("missing market odds", no_patch.warnings)
        self.assertIn("winner_team_id не равен radiant_team_id или dire_team_id", validate_normalized_match(invalid_winner).critical_errors)
        self.assertIn("duplicate heroes in final_draft", validate_normalized_match(duplicate_draft).critical_errors)

    def test_validation_rejects_missing_teams_players_and_incomplete_draft(self) -> None:
        normalizer = MatchNormalizer()
        match = normalizer.normalize({"match_id": 401, "start_time": 100, "radiant_team_id": 1, "radiant_win": True, "players": [{"account_id": 1, "hero_id": 1, "team_id": 1}]}, "unit")
        validation = validate_normalized_match(match)

        self.assertFalse(validation.is_valid_for_training)
        self.assertIn("missing dire_team_id", validation.critical_errors)
        self.assertIn("players count != 10", validation.critical_errors)
        self.assertIn("missing final_draft", validation.critical_errors)

    def test_ingestion_one_match_id_one_normalized_record_and_pandascore_not_historical_source(self) -> None:
        class FakeOpenDota:
            name = "opendota"

            def status(self):
                return SourceStatus("opendota", True, True, [])

            def fetch_recent(self, since_match_id=None):
                rows = []
                for match_id in range(1, 21):
                    rows.append(
                        {
                            "match_id": match_id,
                            "start_time": 100 + match_id,
                            "radiant_team_id": match_id * 10 + 1,
                            "dire_team_id": match_id * 10 + 2,
                            "radiant_win": True,
                            "players": [{"account_id": match_id * 100 + index, "hero_id": index, "team_id": match_id * 10 + 1 if index <= 5 else match_id * 10 + 2} for index in range(1, 11)],
                        }
                    )
                return rows

        with TemporaryDirectory() as directory:
            database = ProMatchDatabase(directory)
            first = MatchIngestionService(database).ingest([FakeOpenDota()])
            second = MatchIngestionService(database).ingest([FakeOpenDota()])

            self.assertEqual(len(database.matches()), 20)
            self.assertEqual(first["added_or_updated"], 20)
            self.assertEqual(second["duplicates"], 20)

    def test_import_json_and_csv_deduplicates_and_rejects_invalid_rows(self) -> None:
        valid = {
            "match_id": 501,
            "start_time": 100,
            "radiant_team_id": 1,
            "dire_team_id": 2,
            "radiant_win": True,
            "players": [{"account_id": index, "hero_id": index, "team_id": 1 if index <= 5 else 2} for index in range(1, 11)],
        }
        with TemporaryDirectory() as directory:
            json_path = f"{directory}/matches.json"
            csv_path = f"{directory}/ids.csv"
            with open(json_path, "w", encoding="utf-8") as handle:
                json.dump([valid, valid], handle)
            with open(csv_path, "w", encoding="utf-8") as handle:
                handle.write("match_id\n999\n")
            database = ProMatchDatabase(directory + "/db")
            json_report = import_match_database_file(json_path, database)
            csv_report = import_match_database_file(csv_path, database)

            self.assertEqual(len(database.matches()), 2)
            self.assertGreaterEqual(json_report["duplicates"], 1)
            self.assertGreaterEqual(csv_report["rejected"], 1)

    def test_role_detection_conflict_between_opendota_and_stratz(self) -> None:
        pick = PlayerHeroPick(1, "Player", 13, "Puck")
        result = RoleDetectionPipeline(
            direct_evidence={
                1: [
                    RoleEvidence("mid", "midlane", 0.85, "opendota", True),
                    RoleEvidence("offlane", "offlane", 0.92, "stratz", True),
                ]
            }
        ).detect([pick])[0]

        self.assertTrue(result.role_conflicts)
        self.assertFalse(result.can_use_for_lane_matchup)
        self.assertTrue(result.manual_confirmation_available)

    def test_source_settings_ui_has_no_csv_import(self) -> None:
        self.assertIn("sourceWizard", APP_HTML)
        self.assertIn("Проверить сбор данных", APP_HTML)
        self.assertIn("Проверить качество базы", APP_HTML)
        self.assertIn("Тест всей программы", APP_HTML)
        self.assertIn("Аудит конвейера", APP_HTML)
        self.assertIn("/api/system/collection-audit", APP_HTML)
        self.assertIn("Живая проверка API", APP_HTML)
        self.assertIn("/api/system/live-source-probe", APP_HTML)
        self.assertIn("Пересчитать", APP_HTML)
        self.assertIn("Текущая карта", APP_HTML)
        self.assertIn("data-page-target=\"workPage\"", APP_HTML)
        self.assertIn("data-page-target=\"checklistPage\"", APP_HTML)
        self.assertIn("Чеклист готовности", APP_HTML)
        self.assertIn("Данные и источники", APP_HTML)
        self.assertIn("Техническое", APP_HTML)
        self.assertIn("readinessChecklist", APP_HTML)
        self.assertIn("/api/system/self-test", APP_HTML)
        self.assertIn("Скачать диагностику MD", APP_HTML)
        self.assertIn("Скачать диагностику JSON", APP_HTML)
        self.assertIn("Скачать тест MD", APP_HTML)
        self.assertIn("Скачать тест JSON", APP_HTML)
        self.assertIn("downloadTextFile", APP_HTML)
        self.assertIn("ВСЕ ПРОВЕРКИ", APP_HTML)
        self.assertNotIn("CSV", APP_HTML)

    def test_source_connection_catalog_contains_required_sources(self) -> None:
        catalog = SourceConnectionCatalog()
        ids = {source.source_id for source in catalog.all()}

        self.assertEqual({"opendota", "pandascore", "valve_steam", "oddin_gg", "the_odds_api"}, ids)
        self.assertIn("match_details", catalog.get("opendota").expected_capabilities)
        self.assertIn("odds", catalog.get("oddin_gg").expected_capabilities)

    def test_source_credentials_mask_and_env_fallback_priority(self) -> None:
        with TemporaryDirectory() as directory:
            path = f"{directory}/credentials.json"
            store = SourceCredentialStore(path)
            old_value = os.environ.get("THE_ODDS_API_KEY")
            os.environ["THE_ODDS_API_KEY"] = "env-token-0000"
            try:
                self.assertEqual(store.get_secret("the_odds_api", "THE_ODDS_API_KEY"), "env-token-0000")
                store.save_secret("the_odds_api", "THE_ODDS_API_KEY", "ui-token-1234")
                self.assertEqual(store.get_secret("the_odds_api", "THE_ODDS_API_KEY"), "ui-token-1234")
                self.assertEqual(store.key_mask("the_odds_api", "THE_ODDS_API_KEY"), "****1234")
                self.assertEqual(mask_secret("abcdef"), "****cdef")
            finally:
                if old_value is None:
                    os.environ.pop("THE_ODDS_API_KEY", None)
                else:
                    os.environ["THE_ODDS_API_KEY"] = old_value

    def test_the_odds_api_key_normalizes_from_query_and_sanitizes_errors(self) -> None:
        self.assertEqual(normalize_credential_value("THE_ODDS_API_KEY", "apiKey=odds-token-1234"), "odds-token-1234")
        self.assertEqual(normalize_credential_value("THE_ODDS_API_KEY", "https://api.the-odds-api.com/v4/sports/?apiKey=odds-token-5678"), "odds-token-5678")
        self.assertNotIn("odds-token-1234", sanitize_text("HTTP 401 https://api.the-odds-api.com/v4/sports/?apiKey=odds-token-1234"))

    def test_oddin_credentials_accept_endpoint_and_token_in_one_field(self) -> None:
        parsed = parse_oddin_credential("endpoint=https://feed.example.test/dota2/odds token=oddin-token-1234")

        self.assertEqual(parsed["endpoint"], "https://feed.example.test/dota2/odds")
        self.assertEqual(parsed["token"], "oddin-token-1234")
        self.assertEqual(normalize_credential_value("ODDIN_API_KEY", "Bearer oddin-token-5678"), "oddin-token-5678")

    def test_source_health_statuses_are_mockable_and_russian(self) -> None:
        with TemporaryDirectory() as directory:
            store = SourceCredentialStore(f"{directory}/credentials.json")
            checker = SourceHealthChecker(credential_store=store)
            checker._check_source = lambda source, key: list(source.expected_capabilities)  # type: ignore[method-assign]

            opendota = checker.check("opendota")
            keyed_missing = checker.check("the_odds_api")
            store.save_secret("the_odds_api", "THE_ODDS_API_KEY", "token-1234")
            keyed_connected = checker.check("the_odds_api")

        self.assertEqual(opendota.status, "no_key_required")
        self.assertEqual(keyed_missing.status, "not_configured")
        self.assertEqual(keyed_missing.error_message_ru, "Ключ не сохранен.")
        self.assertEqual(keyed_connected.status, "connected")
        self.assertEqual(keyed_connected.key_mask, "****1234")

    def test_source_health_maps_invalid_and_rate_limited_keys(self) -> None:
        with TemporaryDirectory() as directory:
            store = SourceCredentialStore(f"{directory}/credentials.json")
            store.save_secret("the_odds_api", "THE_ODDS_API_KEY", "bad-key-1234")
            checker = SourceHealthChecker(credential_store=store)
            checker._check_source = lambda source, key: (_ for _ in ()).throw(ProviderHttpError("rate", status_code=429))  # type: ignore[method-assign]
            limited = checker.check("the_odds_api")
            checker._check_source = lambda source, key: (_ for _ in ()).throw(RuntimeError("invalid token bad-key-1234"))  # type: ignore[method-assign]
            invalid = checker.check("the_odds_api")

        self.assertEqual(limited.status, "rate_limited")
        self.assertEqual(invalid.status, "error")
        self.assertNotIn("bad-key-1234", invalid.raw_error_sanitized or "")

    def test_source_manager_test_collection_and_diagnostic_report_hide_secrets(self) -> None:
        class FakeProvider:
            name = "fake"

            def status(self):
                return SourceStatus("fake", True, True, [])

            def fetch_recent(self, since_match_id=None):
                return [
                    {
                        "match_id": 1000,
                        "start_time": 100,
                        "radiant_team_id": 1,
                        "dire_team_id": 2,
                        "radiant_win": True,
                        "players": [{"account_id": index, "hero_id": index + 1, "team_id": 1 if index <= 5 else 2} for index in range(1, 11)],
                    }
                ]

        with TemporaryDirectory() as directory:
            manager = SourceConnectionManager(f"{directory}/db", f"{directory}/credentials.json")
            manager.credential_store.save_secret("stratz", "STRATZ_API_KEY", "super-secret-9999")
            manager._configured_providers = lambda limit: [FakeProvider()]  # type: ignore[method-assign]
            manager.health_checker.check_all = lambda: [SourceHealthResult("stratz", "connected", 1, 1, ["roles"], [], key_mask="****9999")]  # type: ignore[method-assign]

            collection = manager.test_collection(limit=1)
            diagnostic = manager.diagnostic_report("json")["content"]

        self.assertEqual(collection["stopped_reason"], "target_reached")
        self.assertEqual(collection["matches_saved"], 1)
        self.assertIn("****9999", diagnostic)
        self.assertNotIn("super-secret-9999", diagnostic)

    def test_source_manager_self_test_reports_program_health_and_exclusions(self) -> None:
        class FakeProvider:
            name = "fake"

            def status(self):
                return SourceStatus("fake", True, True, [])

            def fetch_recent(self, since_match_id=None):
                return [
                    {
                        "match_id": 2000,
                        "start_time": 100,
                        "radiant_team_id": 1,
                        "dire_team_id": 2,
                        "radiant_win": True,
                        "players": [{"account_id": 1, "hero_id": 11, "team_id": 1}],
                    }
                ]

        with TemporaryDirectory() as directory:
            manager = SourceConnectionManager(f"{directory}/db", f"{directory}/credentials.json")
            manager._configured_providers = lambda limit: [FakeProvider()]  # type: ignore[method-assign]
            manager.health_checker.check_all = lambda: [SourceHealthResult("opendota", "no_key_required", 1, 1, ["match_details"], [], key_mask=None)]  # type: ignore[method-assign]
            manager.test_collection(limit=1)
            manager.integrity_audit = lambda: (_ for _ in ()).throw(AssertionError("self_test must not run full audit"))  # type: ignore[method-assign]
            report = manager.self_test()

        self.assertIn(report["overall_status"], {"partial", "broken"})
        self.assertGreater(report["summary"]["total_checks"], 5)
        self.assertEqual(report["database"]["total_matches"], 1)
        self.assertTrue(report["database"]["top_exclusion_reasons"])
        self.assertTrue(report["next_actions"])
        areas = {check["area"] for check in report["checks"]}
        self.assertIn("Прогноз", areas)
        self.assertIn("Экспорт", areas)
        self.assertIn("Среда выполнения", areas)

    def test_collection_audit_reports_pipeline_stages_without_network(self) -> None:
        class FakeProvider:
            name = "fake"

            def status(self):
                return SourceStatus("fake", True, True, [])

            def fetch_recent(self, since_match_id=None):
                return [
                    {
                        "match_id": 3000,
                        "start_time": 100,
                        "radiant_team_id": 1,
                        "dire_team_id": 2,
                        "radiant_win": True,
                        "players": [{"account_id": index, "hero_id": index + 1, "team_id": 1 if index <= 5 else 2} for index in range(1, 11)],
                    }
                ]

        with TemporaryDirectory() as directory:
            manager = SourceConnectionManager(f"{directory}/db", f"{directory}/credentials.json")
            manager._configured_providers = lambda limit: [FakeProvider()]  # type: ignore[method-assign]
            manager.test_collection(limit=1)
            audit = manager.collection_audit()

        self.assertIn(audit["overall_status"], {"ready", "partial", "broken"})
        stage_names = {stage["key"] for stage in audit["stages"]}
        self.assertIn("historical_discovery", stage_names)
        self.assertIn("training_dataset", stage_names)
        self.assertIn("market", stage_names)
        self.assertTrue(audit["next_actions"])

    def test_integrity_audit_detects_duplicates_missing_roles_market_and_impossible_draft(self) -> None:
        bad = NormalizedProMatch(
            match_id=1,
            source_ids={"a": "1"},
            start_time=100,
            radiant_team_id=10,
            dire_team_id=20,
            winner_team_id=10,
            final_draft={"radiant": [1, 2, 3, 4, 5], "dire": [5, 6, 7, 8, 9]},
            eligible_for_training=False,
            training_exclusion_reasons=["нет полного финального драфта"],
        )
        duplicate = NormalizedProMatch(
            match_id=1,
            source_ids={"b": "1"},
            start_time=100,
            radiant_team_id=10,
            dire_team_id=20,
            winner_team_id=10,
            final_draft={"radiant": [1, 2, 3, 4, 5], "dire": [6, 7, 8, 9, 10]},
            eligible_for_training=True,
        )

        class FakeDatabase:
            def matches(self):
                return [bad, duplicate]

        audit = DatabaseIntegrityAudit(FakeDatabase()).run()  # type: ignore[arg-type]

        self.assertEqual(audit["status"], "broken")
        self.assertGreater(audit["checks"]["uniqueness"]["duplicate_match_ids"], 0)
        self.assertGreater(audit["checks"]["correctness"]["impossible_hero_duplicates"], 0)
        self.assertEqual(audit["checks"]["market"]["matches_with_market"], 0)

    def test_source_agreement_report_detects_conflict(self) -> None:
        match = NormalizedProMatch(
            match_id=5,
            source_ids={"opendota": "5", "stratz": "5"},
            start_time=100,
            radiant_team_id=1,
            dire_team_id=2,
            winner_team_id=1,
            data_sources=["opendota", "stratz"],
            source_conflicts=["winner_team_id conflict"],
        )

        report = SourceAgreementReport([match]).run()

        self.assertEqual(report["conflicts_count"], 1)
        self.assertTrue(report["conflicts"][0]["requires_manual_review"])

    def test_opendota_cache_roundtrip(self) -> None:
        with TemporaryDirectory() as cache_dir:
            client = OpenDotaClient(cache_dir=cache_dir, cache_ttl_seconds=3600)
            payload = [{"match_id": 1}]

            client._write_cache("/proMatches", payload)

            self.assertEqual(client._read_cache("/proMatches"), payload)

    def test_app_can_build_team_profile_from_recent_pro_matches(self) -> None:
        with TemporaryDirectory() as cache_dir:
            client = OpenDotaClient(cache_dir=cache_dir, cache_ttl_seconds=3600)
            client._write_cache(
                "/proMatches",
                [
                    {
                        "match_id": 1,
                        "radiant_team_id": 36,
                        "dire_team_id": 9338413,
                        "radiant_name": "Natus Vincere",
                        "dire_name": "MOUZ",
                        "radiant_win": True,
                        "duration": 2400,
                        "start_time": 1_800_000_000,
                    }
                ],
            )

            profile = _profile_from_recent_pro_matches(client, 36, 10, None)

        self.assertEqual(profile.name, "Natus Vincere")
        self.assertEqual(len(profile.matches), 1)
        self.assertTrue(profile.matches[0].won)
        self.assertEqual(profile.matches[0].opposing_team_name, "MOUZ")

    def test_app_extracts_lineups_from_match_detail(self) -> None:
        detail = {
            "players": [
                {"account_id": 1, "name": "Player A", "hero_id": 13, "player_slot": 0},
                {"account_id": 2, "name": "Player B", "hero_id": 48, "player_slot": 1},
                {"account_id": 3, "name": "Player C", "hero_id": 129, "player_slot": 2},
                {"account_id": 4, "name": "Player D", "hero_id": 26, "player_slot": 3},
                {"account_id": 5, "name": "Player E", "hero_id": 111, "player_slot": 4},
                {"account_id": 6, "name": "Player F", "hero_id": 17, "player_slot": 128},
                {"account_id": 7, "name": "Player G", "hero_id": 18, "player_slot": 129},
                {"account_id": 8, "name": "Player H", "hero_id": 38, "player_slot": 130},
                {"account_id": 9, "name": "Player I", "hero_id": 86, "player_slot": 131},
                {"account_id": 10, "name": "Player J", "hero_id": 50, "player_slot": 132},
            ]
        }

        lineups = _lineups_from_match_detail(detail)

        self.assertEqual(lineups["radiant"]["heroes"], ["Puck", "Luna", "Mars", "Lion", "Oracle"])
        self.assertEqual(lineups["dire"]["heroes"], ["Storm Spirit", "Sven", "Beastmaster", "Rubick", "Dazzle"])
        self.assertEqual(lineups["radiant"]["players"][0]["player_name"], "Player A")
        self.assertEqual(lineups["dire"]["players"][0]["hero_name"], "Storm Spirit")

    def test_app_normalizes_live_match_with_lineups(self) -> None:
        live = {
            "match_id": "8867373444",
            "activate_time": 1_800_000_000,
            "game_time": 420,
            "team_id_radiant": 7299465,
            "team_id_dire": 2576071,
            "team_name_radiant": "MODUS",
            "team_name_dire": "Yellow Submarine",
            "radiant_score": 3,
            "dire_score": 1,
            "players": [
                {"account_id": 1, "name": "R1", "hero_id": 13, "team": 0, "team_slot": 1, "team_id": 7299465},
                {"account_id": 2, "name": "R2", "hero_id": 48, "team": 0, "team_slot": 2, "team_id": 7299465},
                {"account_id": 3, "name": "R3", "hero_id": 129, "team": 0, "team_slot": 3, "team_id": 7299465},
                {"account_id": 4, "name": "R4", "hero_id": 26, "team": 0, "team_slot": 4, "team_id": 7299465},
                {"account_id": 5, "name": "R5", "hero_id": 111, "team": 0, "team_slot": 5, "team_id": 7299465},
                {"account_id": 6, "name": "D1", "hero_id": 17, "team": 1, "team_slot": 1, "team_id": 2576071},
                {"account_id": 7, "name": "D2", "hero_id": 18, "team": 1, "team_slot": 2, "team_id": 2576071},
                {"account_id": 8, "name": "D3", "hero_id": 38, "team": 1, "team_slot": 3, "team_id": 2576071},
                {"account_id": 9, "name": "D4", "hero_id": 86, "team": 1, "team_slot": 4, "team_id": 2576071},
                {"account_id": 10, "name": "D5", "hero_id": 50, "team": 1, "team_slot": 5, "team_id": 2576071},
            ],
        }

        match = _live_match_payload(live)

        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match["status"], "live")
        self.assertEqual(match["radiant_name"], "MODUS")
        self.assertEqual(match["dire_name"], "Yellow Submarine")
        self.assertEqual(match["series"]["label"], "Серия не указана")
        self.assertEqual(match["current_map"]["match_id"], 8867373444)
        self.assertEqual(match["current_map"]["label"], "Текущая карта 8867373444")
        self.assertEqual(match["current_map"]["radiant_score"], 3)
        self.assertEqual(match["current_map"]["dire_score"], 1)
        self.assertTrue(match["current_map"]["draft_complete"])
        self.assertEqual(match["lineups"]["radiant"]["heroes"], ["Puck", "Luna", "Mars", "Lion", "Oracle"])
        self.assertEqual(match["lineups"]["dire"]["players"][0]["player_name"], "D1")

        service_match = live_match_payload(live)
        self.assertIsNotNone(service_match)
        assert service_match is not None
        self.assertEqual(service_match["current_map"]["draft_complete"], True)
        self.assertEqual(service_match["lineups"]["radiant"]["heroes"], ["Puck", "Luna", "Mars", "Lion", "Oracle"])

    def test_app_normalizes_pandascore_match_as_fallback_without_detail_loading(self) -> None:
        payload = {
            "id": 12345,
            "status": "running",
            "begin_at": "2026-06-27T12:00:00Z",
            "league": {"id": 77},
            "serie": {"id": 88, "full_name": "DreamLeague"},
            "opponents": [
                {"opponent": {"id": 1, "name": "Team A"}},
                {"opponent": {"id": 2, "name": "Team B"}},
            ],
        }

        match = _pandascore_match_payload(payload, "running")

        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match["status"], "live")
        self.assertEqual(match["source"], "PandaScore")
        self.assertFalse(match["can_load_detail"])
        self.assertEqual(match["series"]["label"], "DreamLeague")
        self.assertEqual(match["radiant_name"], "Team A")
        self.assertEqual(match["dire_name"], "Team B")

        service_match = pandascore_match_payload(payload, "running")
        self.assertIsNotNone(service_match)
        assert service_match is not None
        self.assertEqual(service_match["source"], "PandaScore")
        self.assertFalse(service_match["can_load_detail"])

    def test_app_restores_lineups_from_public_payload(self) -> None:
        payload = {
            "radiant": {
                "players": [{"account_id": 1, "player_name": "Player A", "hero_id": 13, "hero_name": "Puck"}]
            },
            "dire": {
                "players": [{"account_id": 2, "player_name": "Player B", "hero_id": 17, "hero_name": "Storm Spirit"}]
            },
        }

        lineups = _lineups_from_payload(payload)

        self.assertEqual(lineups["radiant"]["picks"][0].hero_name, "Puck")
        self.assertEqual(lineups["dire"]["picks"][0].account_id, 2)

    def test_app_builds_player_comfort_from_recent_team_details(self) -> None:
        current = [PlayerHeroPick(1, "Player A", 13, "Puck")]
        match = MatchRecord(
            match_id=1,
            team_id=36,
            team_name="Natus Vincere",
            opposing_team_id=9338413,
            opposing_team_name="MOUZ",
            radiant=True,
            won=True,
            duration_seconds=2400,
            start_time=1_800_000_000,
        )
        detail = {
            "players": [
                {"account_id": 1, "name": "Player A", "hero_id": 13, "player_slot": 0},
                {"account_id": 2, "name": "Player B", "hero_id": 48, "player_slot": 1},
            ]
        }

        fallback = _hero_rows_from_recent_team_details(current, [(match, detail)])
        merged: dict[int, list[dict]] = {1: []}
        _merge_missing_hero_rows(merged, fallback)

        self.assertEqual(merged[1][0]["hero_id"], 13)
        self.assertEqual(merged[1][0]["games"], 1)
        self.assertEqual(merged[1][0]["win"], 1)

    def test_app_counts_recent_roster_appearances(self) -> None:
        match_a = MatchRecord(1, 36, "Natus Vincere", 10, "Opponent", True, True, 2400, 1_800_000_000)
        match_b = MatchRecord(2, 36, "Natus Vincere", 11, "Opponent 2", True, False, 2300, 1_800_010_000)
        detail_a = {
            "players": [
                {"account_id": 1, "name": "Player A", "hero_id": 13, "player_slot": 0},
                {"account_id": 2, "name": "Player B", "hero_id": 48, "player_slot": 1},
            ]
        }
        detail_b = {
            "players": [
                {"account_id": 1, "name": "Player A", "hero_id": 17, "player_slot": 0},
                {"account_id": 3, "name": "Player C", "hero_id": 129, "player_slot": 1},
            ]
        }

        counts = _recent_roster_account_ids_from_details([(match_a, detail_a), (match_b, detail_b)])

        self.assertEqual(counts[1], 2)
        self.assertEqual(counts[2], 1)
        self.assertEqual(counts[3], 1)

    def test_telegram_bot_formats_matches_and_prediction_payload(self) -> None:
        match = {
            "match_id": 42,
            "radiant_team_id": 1,
            "dire_team_id": 2,
            "radiant_name": "Radiant Team",
            "dire_name": "Dire Team",
            "status": "live",
            "source": "OpenDota Live",
            "league_id": 10,
            "series_id": 20,
            "start_time": 100,
            "current_map": {"radiant_score": 5, "dire_score": 7, "duration_seconds": 1200, "draft_complete": True},
            "lineups": {
                "radiant": {"hero_ids": [1, 2, 3, 4, 5]},
                "dire": {"hero_ids": [6, 7, 8, 9, 10]},
            },
        }

        text = format_matches([match])
        payload = prediction_payload_from_match(match)

        self.assertIn("Radiant Team vs Dire Team", text)
        self.assertIn("/predict 1", text)
        self.assertEqual(payload["team_a_id"], 1)
        self.assertEqual(payload["team_b_id"], 2)
        self.assertEqual(payload["side_a"], "radiant")
        self.assertFalse(payload["ai_settings"]["enabled"])

    def test_telegram_bot_inline_keyboards_and_callbacks(self) -> None:
        match = {
            "radiant_name": "Very Long Radiant Team",
            "dire_name": "Very Long Dire Team",
            "status": "live",
        }
        keyboard = matches_keyboard([match])

        self.assertEqual(keyboard["inline_keyboard"][0][0]["callback_data"], "predict:1")
        self.assertIn("Обновить", keyboard["inline_keyboard"][-1][0]["text"])
        self.assertEqual(match_keyboard(3)["inline_keyboard"][0][0]["callback_data"], "predict:3")

        class FakeApi:
            def __init__(self) -> None:
                self.sent: list[tuple[int, str, dict[str, object] | None]] = []
                self.answered: list[str] = []

            def send_message(self, chat_id: int, text: str, reply_markup: dict[str, object] | None = None) -> None:
                self.sent.append((chat_id, text, reply_markup))

            def answer_callback_query(self, callback_query_id: str, text: str = "") -> None:
                self.answered.append(callback_query_id)

        api = FakeApi()
        bot = OracleTelegramBot(TelegramBotConfig(token="test-token"), api=api)  # type: ignore[arg-type]
        bot._handle_update({"callback_query": {"id": "cb1", "data": "help", "message": {"chat": {"id": 777}}}})

        self.assertEqual(api.answered, ["cb1"])
        self.assertEqual(api.sent[0][0], 777)
        self.assertIn("Oracle Dota Bot", api.sent[0][1])
        self.assertIsNotNone(api.sent[0][2])

    def test_telegram_bot_allows_only_configured_users(self) -> None:
        class FakeApi:
            def __init__(self) -> None:
                self.sent: list[tuple[int, str, dict[str, object] | None]] = []

            def send_message(self, chat_id: int, text: str, reply_markup: dict[str, object] | None = None) -> None:
                self.sent.append((chat_id, text, reply_markup))

        api = FakeApi()
        bot = OracleTelegramBot(
            TelegramBotConfig(token="test-token", allowed_usernames=frozenset({"ikauperwood"})),
            api=api,  # type: ignore[arg-type]
        )
        bot._handle_update({"message": {"chat": {"id": 1}, "from": {"id": 10, "username": "Ikauperwood"}, "text": "/help"}})
        bot._handle_update({"message": {"chat": {"id": 2}, "from": {"id": 11, "username": "OtherUser"}, "text": "/help"}})

        self.assertIn("Oracle Dota Bot", api.sent[0][1])
        self.assertEqual(api.sent[1][1], "Доступ к этому боту закрыт.")

    def test_telegram_bot_prediction_message_is_short_and_readable(self) -> None:
        message = format_prediction_message(
            {"radiant_name": "A", "dire_name": "B"},
            {
                "team_a": "A",
                "team_b": "B",
                "team_a_probability": 0.61,
                "team_b_probability": 0.39,
                "confidence": "средняя",
                "prediction_mode": "post_draft",
                "criteria": [
                    {"key": "team_strength", "label": "Сила команды", "team_a_percent": 62, "team_b_percent": 38, "advantage": 0.24, "contribution": 0.04, "available": True},
                    {"key": "market_odds", "label": "Рынок", "available": False},
                ],
                "notes": ["Рынок не найден."],
            },
        )

        self.assertIn("Прогноз: A 61.0%", message)
        self.assertIn("Главные факторы", message)
        self.assertIn("Риски", message)

    def test_telegram_bot_rejects_pandascore_only_predict(self) -> None:
        with self.assertRaises(ValueError):
            prediction_payload_from_match({"source_provider": "pandascore", "radiant_team_id": 1, "dire_team_id": 2})

    def test_services_facade_exposes_interface_entrypoints(self) -> None:
        self.assertTrue(callable(load_current_matches))
        self.assertTrue(callable(predict_from_payload))
        self.assertTrue(callable(review_finished_match))

    def test_build_hero_stats_dataset(self) -> None:
        detail = {
            "radiant_win": True,
            "players": [
                {"hero_id": 1, "player_slot": 0},
                {"hero_id": 2, "player_slot": 1},
                {"hero_id": 3, "player_slot": 2},
                {"hero_id": 4, "player_slot": 3},
                {"hero_id": 5, "player_slot": 4},
                {"hero_id": 6, "player_slot": 128},
                {"hero_id": 7, "player_slot": 129},
                {"hero_id": 8, "player_slot": 130},
                {"hero_id": 9, "player_slot": 131},
                {"hero_id": 10, "player_slot": 132},
            ],
        }
        with TemporaryDirectory() as output_dir:
            output_path = f"{output_dir}/hero_stats.json"
            result = build_hero_stats_dataset([detail], output_path)
            with open(output_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)

        self.assertEqual(result.matches_used, 1)
        self.assertEqual(payload["heroes"]["1"]["winrate"], 1.0)
        self.assertEqual(payload["heroes"]["6"]["winrate"], 0.0)
        self.assertIn("1+2", payload["pairs"])
        self.assertIn("1_vs_6", payload["matchups"])

    def test_build_hero_stats_dataset_can_filter_by_start_time(self) -> None:
        old_detail = {
            "start_time": 1_700_000_000,
            "radiant_win": True,
            "players": [
                {"hero_id": 1, "player_slot": 0},
                {"hero_id": 2, "player_slot": 1},
                {"hero_id": 3, "player_slot": 2},
                {"hero_id": 4, "player_slot": 3},
                {"hero_id": 5, "player_slot": 4},
                {"hero_id": 6, "player_slot": 128},
                {"hero_id": 7, "player_slot": 129},
                {"hero_id": 8, "player_slot": 130},
                {"hero_id": 9, "player_slot": 131},
                {"hero_id": 10, "player_slot": 132},
            ],
        }
        new_detail = {
            "start_time": 1_800_000_000,
            "radiant_win": False,
            "players": [
                {"hero_id": 11, "player_slot": 0},
                {"hero_id": 12, "player_slot": 1},
                {"hero_id": 13, "player_slot": 2},
                {"hero_id": 14, "player_slot": 3},
                {"hero_id": 15, "player_slot": 4},
                {"hero_id": 16, "player_slot": 128},
                {"hero_id": 17, "player_slot": 129},
                {"hero_id": 18, "player_slot": 130},
                {"hero_id": 19, "player_slot": 131},
                {"hero_id": 20, "player_slot": 132},
            ],
        }

        with TemporaryDirectory() as output_dir:
            output_path = f"{output_dir}/hero_stats.json"
            result = build_hero_stats_dataset(
                [old_detail, new_detail],
                output_path,
                since_start_time=1_750_000_000,
                since_label="2025-06-15",
            )
            with open(output_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)

        self.assertEqual(result.matches_requested, 2)
        self.assertEqual(result.matches_filtered, 1)
        self.assertEqual(result.matches_used, 1)
        self.assertNotIn("1", payload["heroes"])
        self.assertIn("11", payload["heroes"])
        self.assertEqual(payload["filters"]["since"], "2025-06-15")

    def test_parse_since_date(self) -> None:
        self.assertEqual(parse_since_date("2026-06-26"), 1_782_432_000)
        with self.assertRaises(ValueError):
            parse_since_date("26-06-2026")


if __name__ == "__main__":
    unittest.main()
