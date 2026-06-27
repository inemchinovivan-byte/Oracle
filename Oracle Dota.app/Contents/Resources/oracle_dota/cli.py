from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .backtest import (
    backtest_head_to_head,
    backtest_pro_matches,
    compare_elo_on_pro_matches,
    sweep_weight_configs_on_pro_matches,
)
from .config import ConfigError, load_model_config, load_model_configs
from .data import demo_team_a, demo_team_b
from .draft import parse_draft
from .hero_stats import HeroStatsDataset, build_hero_stats_dataset
from .opendota import OpenDotaClient, OpenDotaError
from .predictor import PredictionInput, predict_match
from .report import format_backtest, format_backtest_comparison, format_backtest_sweep, format_prediction


def add_cache_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--no-cache", action="store_true", help="Disable OpenDota response cache.")
    parser.add_argument("--cache-ttl", type=int, default=21_600, help="OpenDota cache TTL in seconds.")
    parser.add_argument("--cache-dir", default=".oracle_cache/opendota", help="OpenDota cache directory.")


def add_model_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--weights", help="Path to a JSON model-weight config.")


def add_hero_stats_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--hero-stats", help="Path to generated hero stats JSON.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oracle-dota",
        description="Explainable pre-draft Dota 2 match prediction MVP.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    predict = subparsers.add_parser("predict", help="Predict a match from OpenDota team ids.")
    predict.add_argument("--team-a", type=int, required=True, help="OpenDota team id for team A.")
    predict.add_argument("--team-b", type=int, required=True, help="OpenDota team id for team B.")
    predict.add_argument("--name-a", help="Optional display name for team A.")
    predict.add_argument("--name-b", help="Optional display name for team B.")
    predict.add_argument("--limit", type=int, default=50, help="Recent matches per team to analyze.")
    predict.add_argument(
        "--side-a",
        choices=("radiant", "dire", "unknown"),
        default="unknown",
        help="Known side for team A on the map.",
    )
    predict.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    predict.add_argument(
        "--draft-a",
        help='Comma-separated Team A heroes, e.g. "Puck, Luna, Mars, Lion, Oracle".',
    )
    predict.add_argument(
        "--draft-b",
        help='Comma-separated Team B heroes, e.g. "Storm Spirit, Sven, Beastmaster, Rubick, Dazzle".',
    )
    predict.add_argument("--disable-elo", action="store_true", help="Disable Elo team-strength criterion.")
    predict.add_argument("--forecast-model", help="Путь к обученной модели (data/forecast_model.json).")
    predict.add_argument("--pro-db", default="data/pro_database", help="База pro_database для Elo/винрейтов модели.")
    add_model_config_args(predict)
    add_hero_stats_arg(predict)
    add_cache_args(predict)

    demo = subparsers.add_parser("demo", help="Run an offline prediction with bundled sample data.")
    demo.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    demo.add_argument("--with-draft", action="store_true", help="Include a bundled sample draft.")

    backtest = subparsers.add_parser("backtest", help="Backtest head-to-head predictions without future leakage.")
    backtest.add_argument("--team-a", type=int, help="OpenDota team id for team A.")
    backtest.add_argument("--team-b", type=int, help="OpenDota team id for team B.")
    backtest.add_argument("--name-a", help="Optional display name for team A.")
    backtest.add_argument("--name-b", help="Optional display name for team B.")
    backtest.add_argument("--limit", type=int, default=100, help="Recent matches per team to fetch.")
    backtest.add_argument("--min-history", type=int, default=3, help="Minimum prior maps required for each team.")
    backtest.add_argument("--max-cases", type=int, help="Maximum evaluated head-to-head maps.")
    backtest.add_argument("--demo", action="store_true", help="Use bundled sample data.")
    backtest.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    backtest.add_argument("--disable-elo", action="store_true", help="Disable Elo team-strength criterion.")
    add_model_config_args(backtest)
    add_hero_stats_arg(backtest)
    add_cache_args(backtest)

    backtest_pro = subparsers.add_parser("backtest-pro", help="Backtest recent OpenDota pro matches.")
    backtest_pro.add_argument("--matches", type=int, default=20, help="Recent pro matches to evaluate.")
    backtest_pro.add_argument("--history-limit", type=int, default=80, help="Recent team matches to fetch per team.")
    backtest_pro.add_argument("--min-history", type=int, default=10, help="Minimum prior maps required for each team.")
    backtest_pro.add_argument("--max-cases", type=int, help="Maximum evaluated pro matches.")
    backtest_pro.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    backtest_pro.add_argument("--disable-elo", action="store_true", help="Disable Elo team-strength criterion.")
    backtest_pro.add_argument("--compare-elo", action="store_true", help="Run the same backtest with and without Elo.")
    backtest_pro.add_argument("--include-drafts", action="store_true", help="Fetch match details and include real drafts.")
    backtest_pro.add_argument(
        "--sweep-weights",
        nargs="+",
        help="Evaluate multiple JSON model-weight configs and rank them by log loss.",
    )
    add_model_config_args(backtest_pro)
    add_hero_stats_arg(backtest_pro)
    add_cache_args(backtest_pro)

    hero_stats = subparsers.add_parser("build-hero-stats", help="Build hero draft statistics from recent pro matches.")
    hero_stats.add_argument("--matches", type=int, default=20, help="Recent pro matches to download and analyze.")
    hero_stats.add_argument("--output", default="data/hero_stats.json", help="Output JSON path.")
    hero_stats.add_argument(
        "--since",
        help="Only include matches on or after this UTC date, formatted as YYYY-MM-DD.",
    )
    hero_stats.add_argument("--json", action="store_true", help="Print machine-readable summary.")
    add_cache_args(hero_stats)

    build_pro = subparsers.add_parser(
        "build-pro-db",
        help="Собрать официальную базу pro_database (нормализация, валидация, аудит).",
    )
    build_pro.add_argument("--target", type=int, default=10_000, help="Сколько валидных матчей собрать.")
    build_pro.add_argument("--root", default="data/pro_database", help="Корневая папка базы pro_database.")
    build_pro.add_argument("--json", action="store_true", help="Печатать итоговую статистику как JSON.")

    hero_kb = subparsers.add_parser(
        "build-hero-kb",
        help="Сгенерировать hero knowledge base из собранных матчей (по всем героям).",
    )
    hero_kb.add_argument("--root", default="data/pro_database", help="Корневая папка базы pro_database.")
    hero_kb.add_argument("--output", default="data/hero_knowledge_base.json", help="Куда сохранить KB.")
    hero_kb.add_argument("--constants", default="data/dotaconstants", help="Папка dotaconstants для кит-свойств.")
    hero_kb.add_argument("--combat-sample", type=int, default=8000, help="Сколько raw-матчей читать для боевых свойств (0 = все).")
    hero_kb.add_argument("--no-combat", action="store_true", help="Не выводить боевые свойства из raw (быстрее).")
    hero_kb.add_argument("--json", action="store_true", help="Печатать сводку как JSON.")

    train = subparsers.add_parser(
        "train",
        help="Обучить модель прогноза по pro_database (Elo+форма+винрейты, с калибровкой).",
    )
    train.add_argument("--root", default="data/pro_database", help="Корневая папка базы pro_database.")
    train.add_argument("--output", default="data/forecast_model.json", help="Куда сохранить модель.")
    train.add_argument("--test-fraction", type=float, default=0.25, help="Доля свежих матчей в тест-сплите.")
    train.add_argument("--json", action="store_true", help="Печатать метрики как JSON.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        if args.command == "demo":
            prediction = predict_match(
                PredictionInput(
                    team_a=demo_team_a(),
                    team_b=demo_team_b(),
                    side_a="unknown",
                    draft_a=["Puck", "Luna", "Mars", "Lion", "Oracle"] if args.with_draft else None,
                    draft_b=["Storm Spirit", "Sven", "Beastmaster", "Rubick", "Dazzle"] if args.with_draft else None,
                )
            )
            if args.json:
                print(json.dumps(prediction.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(format_prediction(prediction))
            return 0
        if args.command == "backtest":
            if args.demo:
                team_a = demo_team_a()
                team_b = demo_team_b()
            else:
                if args.team_a is None or args.team_b is None:
                    print("backtest requires --team-a and --team-b unless --demo is used", file=sys.stderr)
                    return 2
                client = build_opendota_client(args)
                team_a = client.get_team_profile(args.team_a, args.limit, args.name_a)
                team_b = client.get_team_profile(args.team_b, args.limit, args.name_b)
            result = backtest_head_to_head(
                team_a,
                team_b,
                args.min_history,
                args.max_cases,
                use_elo=not args.disable_elo,
                config=load_model_config(args.weights),
                hero_stats=load_hero_stats(args.hero_stats),
            )
            if args.json:
                print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(format_backtest(result))
            return 0

        if args.command == "backtest-pro":
            client = build_opendota_client(args)
            matches = client.get_pro_matches(args.matches)
            team_ids = sorted({match.radiant_team_id for match in matches} | {match.dire_team_id for match in matches})
            profiles_by_team_id = {
                team_id: client.get_team_profile(team_id, args.history_limit)
                for team_id in team_ids
            }
            match_details_by_id = load_match_details(client, matches) if args.include_drafts else None
            if args.sweep_weights:
                configs = load_model_configs(args.sweep_weights)
                sweep = sweep_weight_configs_on_pro_matches(
                    matches,
                    profiles_by_team_id,
                    configs,
                    args.min_history,
                    args.max_cases,
                    use_elo=not args.disable_elo,
                    hero_stats=load_hero_stats(args.hero_stats),
                    match_details_by_id=match_details_by_id,
                )
                if args.json:
                    print(json.dumps(sweep.to_dict(), ensure_ascii=False, indent=2))
                else:
                    print(format_backtest_sweep(sweep))
                return 0
            if args.compare_elo:
                comparison = compare_elo_on_pro_matches(
                    matches,
                    profiles_by_team_id,
                    args.min_history,
                    args.max_cases,
                    config=load_model_config(args.weights),
                    hero_stats=load_hero_stats(args.hero_stats),
                    match_details_by_id=match_details_by_id,
                )
                if args.json:
                    print(json.dumps(comparison.to_dict(), ensure_ascii=False, indent=2))
                else:
                    print(format_backtest_comparison(comparison))
                return 0
            result = backtest_pro_matches(
                matches,
                profiles_by_team_id,
                args.min_history,
                args.max_cases,
                use_elo=not args.disable_elo,
                config=load_model_config(args.weights),
                hero_stats=load_hero_stats(args.hero_stats),
                match_details_by_id=match_details_by_id,
            )
            if args.json:
                print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(format_backtest(result))
            return 0

        if args.command == "build-hero-stats":
            client = build_opendota_client(args)
            since_start_time = parse_since_date(args.since)
            matches = client.get_pro_matches(args.matches)
            selected_matches = [
                match for match in matches
                if since_start_time is None or match.start_time >= since_start_time
            ]
            details = [client.get_match_detail(match.match_id) for match in selected_matches]
            result = build_hero_stats_dataset(
                details,
                args.output,
                since_start_time=since_start_time,
                since_label=args.since,
                source_matches_requested=len(matches),
            )
            if args.json:
                print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(
                    "\n".join(
                        [
                            f"Hero stats written to {result.output_path}",
                            f"- Matches requested: {result.matches_requested}",
                            f"- Matches filtered: {result.matches_filtered}",
                            f"- Matches used: {result.matches_used}",
                            f"- Heroes: {result.heroes}",
                            f"- Hero pairs: {result.pairs}",
                            f"- Hero matchups: {result.matchups}",
                        ]
                    )
                )
            return 0

        if args.command == "build-pro-db":
            from .pro_database import ProMatchDatabase
            from .pro_database.builder import ProDatabaseBuilder
            from .pro_database.providers import OpenDotaProvider

            resolve_opendota_api_key(None)  # прогреет окружение из .env при необходимости
            database = ProMatchDatabase(args.root)
            builder = ProDatabaseBuilder(database, OpenDotaProvider(api_key=resolve_opendota_api_key(None)))
            stats = builder.build_pro_database_fast(
                args.target,
                progress=None if args.json else (lambda s: print(
                    f"  собрано валидных {s['valid']}/{s['target']} "
                    f"(скачано {s['fetched']}, брак {s['rejected']}, ошибок {s['failed']})",
                    file=sys.stderr,
                )),
            )
            if args.json:
                print(json.dumps(stats, ensure_ascii=False, indent=2))
            else:
                print(
                    f"Готово: валидных {stats['valid']}, брак {stats['rejected']}, "
                    f"ошибок {stats['failed']}, причина остановки: {stats['stopped_reason']}."
                )
            return 0

        if args.command == "build-hero-kb":
            from .hero_kb_builder import (
                build_hero_kb_from_matches,
                derive_combat_from_raw,
                derive_kit_traits,
                save_hero_kb,
            )
            from .pro_database import ProMatchDatabase

            database = ProMatchDatabase(args.root)
            kit = derive_kit_traits(args.constants)
            combat: dict = {}
            roles: dict = {}
            if not args.no_combat:
                print("Считаю боевые свойства и роли из raw-матчей…", file=sys.stderr)
                combat, roles = derive_combat_from_raw(
                    f"{args.root}/raw", sample=(args.combat_sample or None)
                )
            kb = build_hero_kb_from_matches(database.matches(), combat=combat, kit=kit, roles_override=roles)
            kb["meta"]["kit_heroes"] = len(kit)
            kb["meta"]["combat_heroes"] = len(combat)
            save_hero_kb(kb, args.output)
            if args.json:
                print(json.dumps(kb["meta"], ensure_ascii=False, indent=2))
            else:
                meta = kb["meta"]
                print(
                    f"Hero knowledge base сохранена в {args.output}: "
                    f"{meta['heroes']} героев из {meta['matches_used']} матчей "
                    f"(боевые: {meta['combat_heroes']}, кит: {meta['kit_heroes']})."
                )
            return 0

        if args.command == "train":
            from .pro_database import ProMatchDatabase
            from .training_pipeline import facts_from_pro_database, build_feature_rows, train_and_evaluate, save_model

            database = ProMatchDatabase(args.root)
            facts = facts_from_pro_database(database.matches())
            rows = build_feature_rows(facts)
            model = train_and_evaluate(rows, test_fraction=args.test_fraction)
            save_model(model, args.output)
            if args.json:
                print(json.dumps(model, ensure_ascii=False, indent=2))
            else:
                m = model["metrics"]
                print(
                    "\n".join(
                        [
                            f"Модель обучена на {model['training_rows']} матчах, сохранена в {args.output}.",
                            f"Признаки/веса: " + ", ".join(f"{k}={v:+.3f}" for k, v in model["coefficients"].items()),
                            f"Калибровка (temperature): {model['calibration']['temperature']}",
                            "--- Честная оценка на свежем тест-сплите ---",
                            f"- Матчей в тесте: {m['test_rows']}",
                            f"- Accuracy: {m['test_accuracy']:.3f}",
                            f"- Log loss: {m['test_log_loss']:.3f}  (случайное = 0.693)",
                            f"- Brier: {m['test_brier']:.3f}",
                            f"- Calibration error: {m['test_calibration_error']:.3f}",
                            f"- Для сравнения, только Elo: acc {m['elo_only_accuracy']:.3f}, log loss {m['elo_only_log_loss']:.3f}",
                        ]
                    )
                )
            return 0

        if args.command == "predict":
            client = build_opendota_client(args)
            team_a = client.get_team_profile(args.team_a, args.limit, args.name_a)
            team_b = client.get_team_profile(args.team_b, args.limit, args.name_b)
            stats_engine, forecast_model = load_forecast_model(args.forecast_model, args.pro_db)
            prediction = predict_match(
                PredictionInput(
                    team_a=team_a,
                    team_b=team_b,
                    side_a=args.side_a,
                    draft_a=parse_draft(args.draft_a),
                    draft_b=parse_draft(args.draft_b),
                    use_elo=not args.disable_elo,
                    config=load_model_config(args.weights),
                    hero_stats=load_hero_stats(args.hero_stats),
                    stats_engine=stats_engine,
                    forecast_model=forecast_model,
                )
            )
    except OpenDotaError as exc:
        print(f"OpenDota error: {exc}", file=sys.stderr)
        return 2
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(prediction.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(format_prediction(prediction))

    return 0


def build_opendota_client(args: argparse.Namespace) -> OpenDotaClient:
    return OpenDotaClient(
        cache_dir=args.cache_dir,
        cache_ttl_seconds=args.cache_ttl,
        use_cache=not args.no_cache,
        api_key=resolve_opendota_api_key(getattr(args, "api_key", None)),
    )


def resolve_opendota_api_key(explicit: str | None) -> str | None:
    """Ключ OpenDota: флаг --api-key -> переменная окружения -> .env."""
    if explicit:
        return explicit
    from os import environ

    from .ai_analysis import _default_env_path, _read_dotenv

    env_value = environ.get("OPENDOTA_API_KEY")
    if env_value and env_value.strip():
        return env_value.strip()
    dotenv_value = _read_dotenv(_default_env_path()).get("OPENDOTA_API_KEY")
    if dotenv_value and dotenv_value.strip() and "ВСТАВЬ" not in dotenv_value:
        return dotenv_value.strip()
    return None


def load_forecast_model(model_path: str | None, pro_db_root: str) -> tuple[Any, dict | None]:
    """Загрузить обученную модель и построить StatsEngine из pro_database.

    Возвращает (None, None), если модель не указана или базы нет — тогда
    предсказатель остаётся на эвристике.
    """
    if not model_path or not Path(model_path).exists():
        return None, None
    from .pro_database import ProMatchDatabase
    from .training_pipeline import StatsEngine

    with Path(model_path).open("r", encoding="utf-8") as handle:
        model = json.load(handle)
    engine = StatsEngine.from_pro_database(ProMatchDatabase(pro_db_root))
    return engine, model


def load_hero_stats(path: str | None) -> HeroStatsDataset | None:
    if not path:
        return None
    return HeroStatsDataset.from_file(path)


def load_match_details(client: OpenDotaClient, matches: list) -> dict[int, dict]:
    return {match.match_id: client.get_match_detail(match.match_id) for match in matches}


def parse_since_date(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        date = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise ValueError("--since must be formatted as YYYY-MM-DD") from exc
    return int(date.timestamp())
