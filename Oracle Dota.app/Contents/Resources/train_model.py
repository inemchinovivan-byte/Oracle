from __future__ import annotations

import argparse
import json
from pathlib import Path

from oracle_dota.ml_model import save_model, train_logistic_regression
from oracle_dota.pro_database import ProMatchDatabase
from oracle_dota.pro_database.providers import OpenDotaProvider


DEFAULT_FEATURES = [
    "team_a_recent_form",
    "team_b_recent_form",
    "team_a_elo_proxy",
    "team_b_elo_proxy",
    "team_a_history_count",
    "team_b_history_count",
    "draft_score_delta",
    "lane_delta",
    "synergy_delta",
    "counter_delta",
    "comfort_delta",
    "win_condition_delta",
    "data_quality_score",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Oracle Dota stdlib logistic model.")
    subparsers = parser.add_subparsers(dest="command")
    train = subparsers.add_parser("train", help="Train ML model from historical dataset.")
    train.add_argument("--dataset", required=True)
    train.add_argument("--output", default="data/ml_model.json")
    train.add_argument("--features", nargs="*", default=DEFAULT_FEATURES)
    update = subparsers.add_parser("update-db", help="Update local pro match database from API providers.")
    update.add_argument("--source", choices=["opendota"], default="opendota")
    update.add_argument("--target", type=int, default=10_000)
    update.add_argument("--database-root", default="data/pro_database")
    args = parser.parse_args()

    if args.command == "update-db":
        database = ProMatchDatabase(args.database_root)
        provider = OpenDotaProvider()
        result = provider.fetch_matches_until_target_count(args.target)
        saved = 0
        duplicates = 0
        for row in result["matches"]:
            outcome = database.add_raw(provider.name, row)
            saved += int(outcome["saved"])
            duplicates += int(outcome["duplicate"])
        status = database.status()
        progress = {
            **result["progress"],
            "сохранено": saved,
            "дублей_в_базе": duplicates,
            "пригодно_для_обучения": status.get("eligible_for_training", 0),
            "не_пригодно_для_обучения": status.get("excluded_from_training", 0),
            "статус_базы": status,
        }
        print(json.dumps(progress, ensure_ascii=False, indent=2))
        return

    if args.command is None:
        parser.print_help()
        return

    with Path(args.dataset).open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list):
        raise ValueError("Dataset must be a JSON list.")
    model = train_logistic_regression(rows, args.features)
    save_model(model, args.output)
    print(json.dumps({"output": args.output, "metrics": model["metrics"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
