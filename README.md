# Oracle Dota

Oracle Dota is an early MVP for explainable Dota 2 match prediction.

The current version focuses on an explainable forecast:

- fetches recent team matches from OpenDota;
- compares Elo team strength, form, momentum, side performance, match experience, closing speed, and head-to-head history;
- optionally analyzes draft tags such as teamfight, control, tempo, scaling, objectives, saves, and counterpicks;
- returns a calibrated-looking probability with per-criterion contributions;
- separates model probability, confidence, Data Quality Score, leakage checks, and AI explanation;
- supports player comfort, roster stability, lane/draft breakdown, external context records, ML fallback, and post-match review.

This is not betting advice. The goal is to build a transparent analytical engine whose predictions can later be validated against historical matches and market odds.

## Quick Start

Launch the macOS app:

```bash
open "Oracle Dota.app"
```

The app opens a local browser interface, loads current/recent OpenDota pro matches, and fills team IDs when you click a match.

Project structure and refactor rules are documented in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). New UI/bot/CLI code should use
`oracle_dota.services` instead of importing private helpers from another
interface module.

Run the Telegram bot:

```bash
export TELEGRAM_BOT_TOKEN="token_from_BotFather"
python3 run_oracle_bot.py
```

Bot commands:

- `/matches` - short list of live/upcoming matches.
- `/matches 15` - load up to 15 matches.
- `/predict 1` - forecast the selected match from the last list.
- `/refresh` - reload match list.

The bot also sends inline buttons: match selection, refresh, help, and
recalculate prediction. This works inside Telegram without a public HTTPS mini
app URL.

The bot uses the same forecast engine as the app. PandaScore-only rows can appear in the match list as schedule fallback, but prediction is calculated only when OpenDota-compatible team ids are available.

Run an offline demo:

```bash
python3 -m oracle_dota demo
```

Run an offline demo with draft analysis:

```bash
python3 -m oracle_dota demo --with-draft
```

Predict with OpenDota team ids:

```bash
python3 -m oracle_dota predict --team-a 39 --team-b 2163 --limit 50
```

If you know the side for the first map:

```bash
python3 -m oracle_dota predict --team-a 39 --team-b 2163 --side-a radiant
```

Add known drafts:

```bash
python3 -m oracle_dota predict \
  --team-a 39 \
  --team-b 2163 \
  --draft-a "Puck, Luna, Mars, Lion, Oracle" \
  --draft-b "Storm Spirit, Sven, Beastmaster, Rubick, Dazzle"
```

JSON output:

```bash
python3 -m oracle_dota predict --team-a 39 --team-b 2163 --json
```

Backtest direct historical maps without future leakage:

```bash
python3 -m oracle_dota backtest --team-a 39 --team-b 2163 --limit 120 --min-history 10
```

Backtest recent pro matches:

```bash
python3 -m oracle_dota backtest-pro --matches 20 --history-limit 100 --min-history 10
```

Backtest recent pro matches with real draft details:

```bash
python3 -m oracle_dota backtest-pro \
  --matches 20 \
  --history-limit 100 \
  --min-history 10 \
  --include-drafts \
  --hero-stats data/hero_stats.json
```

Compare the same pro backtest with and without Elo:

```bash
python3 -m oracle_dota backtest-pro --matches 50 --history-limit 120 --min-history 10 --compare-elo
```

Try different model-weight configs:

```bash
python3 -m oracle_dota backtest-pro \
  --matches 50 \
  --history-limit 120 \
  --min-history 10 \
  --sweep-weights configs/balanced.json configs/elo_heavy.json configs/form_heavy.json
```

Build hero draft statistics from recent pro match details:

```bash
python3 -m oracle_dota build-hero-stats --matches 50 --output data/hero_stats.json
```

Build a fresher meta slice by date, for example only matches since June 15, 2026:

```bash
python3 -m oracle_dota build-hero-stats \
  --matches 200 \
  --since 2026-06-15 \
  --output data/hero_stats_patch.json
```

Use generated hero stats in a draft-aware prediction:

```bash
python3 -m oracle_dota predict \
  --team-a 39 \
  --team-b 2163 \
  --draft-a "Puck, Luna, Mars, Lion, Oracle" \
  --draft-b "Storm Spirit, Sven, Beastmaster, Rubick, Dazzle" \
  --hero-stats data/hero_stats_patch.json
```

OpenDota responses are cached in `.oracle_cache/opendota` for 6 hours by default.

```bash
python3 -m oracle_dota backtest-pro --matches 50 --history-limit 120 --cache-ttl 86400
python3 -m oracle_dota predict --team-a 39 --team-b 2163 --no-cache
python3 -m oracle_dota predict --team-a 39 --team-b 2163 --disable-elo
python3 -m oracle_dota predict --team-a 39 --team-b 2163 --weights configs/elo_heavy.json
```

Offline backtest demo:

```bash
python3 -m oracle_dota backtest --demo --min-history 1
```

## What The MVP Analyzes

- Recent weighted win rate.
- Chronological Elo team strength from known historical maps.
- Short-term momentum.
- Radiant/Dire performance when side is known.
- Experience/data volume.
- Average game duration in wins and losses.
- Head-to-head results found in recent team histories.
- Draft teamfight/control/tempo/scaling/objectives/save/counterpick profile when heroes are provided.
- Data confidence, so thin samples do not look precise.
- Backtesting metrics: accuracy, Brier score, log loss, calibration error, confidence bucket accuracy, upset rate, favorite overconfidence rate, average predicted probability, and actual win rate.
- Separate backtest modes: pre-draft, draft-in-progress, and post-draft.
- Baselines: Radiant, recent form, Elo, market odds when supplied, heuristic pre-draft, heuristic post-draft, and ML when a trained model exists.
- Generated hero datasets: hero winrate, side winrate, same-team hero pair winrate, and hero-vs-hero matchup winrate.
- Full hero id/name registry for readable draft-aware reports; expert draft tags are still partial and intentionally conservative.

## Forecast Layers

Pre-draft forecast uses only team history known before the target match: Elo-style strength, recent form, momentum, side performance when known, experience, closing speed, and head-to-head history.

Post-draft forecast adds hero and draft context: hero strength, lanes, synergy, counterpicks, save/sustain, comfort, and win conditions. Draft analysis is capped so one draft heuristic cannot swing the whole prediction too far.

Data Quality checks whether the forecast has enough history, target start time, side assignment, draft, lineups, hero stats, market odds, and a leakage-safe history filter. Low quality pulls confidence down and creates warnings instead of crashing.

Backtest protects against future leakage by filtering history before the target match start time. `backtest_report.md` summarizes mode-level metrics, baseline comparison, overconfidence, weak areas, and recommendations.

ML is optional. `train_model.py` trains a simple standard-library logistic model from a historical JSON dataset and saves it as JSON. If the model file is missing, unsupported, underfed, or broken, the app falls back to the heuristic model and reports the reason.

AI is optional and does not change the probability. Without `AI_API_KEY`, the app still runs and shows a local mock/safety audit. The AI layer has five roles: human report, data audit, draft explanation, confirmed external context summary, and forecast critic. It may explain and criticize the model, but it must not override the model probability or invent external facts.

External context can be passed as structured records with `source_name`, `source_url`, `published_at`, `team`, `context_type`, `summary`, `confidence`, and `raw_text_excerpt`. Without sources, the report must say: “Подтвержденный внешний контекст не найден.”

Post-match review uses the saved prediction snapshot plus the actual result. It identifies whether the forecast was correct, which factors worked or failed, and what should be improved without recalculating the match with future data.

## Production Forecasting Foundation

The project now includes a production-oriented architecture for a 10,000-50,000 pro-match database:

- `oracle_dota/pro_database/`: raw storage, normalized match format, source registry, deduplication, ingestion, eligibility checks, source/missing-data reports.
- `oracle_dota/role_detection/`: role and lane confirmation pipeline with direct evidence, historical evidence, draft-logic checks, and manual confirmation.
- `oracle_dota/hero_database/`: factual hero, synergy, counter, and lane-matchup stats with sample-size thresholds. Small samples are marked `insufficient_data` and excluded from model use.
- `oracle_dota/player_database/`: player-hero comfort with minimum sample requirements. No average comfort is inserted when data is missing.
- `oracle_dota/market/`: odds normalization and no-vig market probabilities. Missing market stays `null`, not 50/50.
- `oracle_dota/modeling/`: baseline models, calibration metrics, ensemble logic, and controlled retraining/model registry.
- `oracle_dota/backtesting/`: snapshot storage and backtest warnings for small samples and databases below 10,000 matches.
- `oracle_dota/ai_audit/` and `openai_client.py`: optional AI audit. OpenAI can explain and audit, but cannot change `final_probability`.

The database status is shown in the UI. If sources such as STRATZ, PandaScore, DatDota, or market APIs are not configured, the UI reports which data is unavailable and does not hide the gap behind mean imputation.

## Remaining Limits

1. Tune feature weights using draft-aware `backtest-pro --include-drafts` on larger cached samples.
2. Expand expert draft tags to all heroes and make them patch-specific.
3. Add STRATZ or replay-derived lane/objective features.
4. Train and compare a larger time-split ML model, preferably LightGBM/CatBoost if dependencies are added deliberately.
5. Calibrate probabilities on larger samples and track per-tournament drift.
6. Add automated source collectors for confirmed roster/news context.
