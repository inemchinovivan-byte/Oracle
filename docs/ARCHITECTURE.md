# Oracle Dota Architecture

Oracle Dota is being split into clear layers. The current code is still in a
transition phase, but new code should follow this structure.

## Target Layers

```text
oracle_dota/
  core/              pure prediction math and probability logic
  domain/            Dota concepts: draft, heroes, players, lanes, roster
  data_sources/      external APIs: OpenDota, PandaScore, market providers
  storage/           local database, cache, snapshots, reports persistence
  services/          application use cases used by UI, bot, and CLI
  interfaces/
    web/             browser UI and HTTP handlers
    telegram/        Telegram bot adapter
    cli/             command line adapter
  training/          backtests, calibration, model training
  reports/           markdown/json export builders
```

## Current Transitional Map

| Area | Current files | Target |
| --- | --- | --- |
| Prediction core | `predictor.py`, `models.py`, `features.py`, `elo.py`, `modes.py` | `core/` |
| Draft and Dota domain | `draft.py`, `draft_analysis.py`, `hero_*`, `player_database/`, `role_detection/` | `domain/` |
| Sources | `opendota.py`, `market/`, `source_connections/` | `data_sources/` |
| Local pro database | `pro_database/` | `storage/pro_database/` |
| Match discovery | `services/matches.py` | `services/matches.py` |
| Prediction orchestration | `services/prediction.py` | `services/prediction.py` |
| Post-match review | `services/review.py` | `services/review.py` |
| App use cases | `services/runtime.py`, service facade | `services/` |
| Web UI | `web_app.py`, `interfaces/web/server.py`, `interfaces/web/templates/app.html`, `interfaces/web/static/` | `interfaces/web/` |
| Telegram bot | `telegram_bot.py` | `interfaces/telegram/` |
| CLI | `cli.py` | `interfaces/cli/` |

## Dependency Rule

Interfaces may depend on services. Services may depend on core, domain,
storage, and data sources. Core/domain code must not depend on web, Telegram,
or CLI.

```text
interfaces -> services -> core/domain/storage/data_sources
```

During the transition, `oracle_dota/services/facade.py` wraps the existing
web helpers. New interface code must call the facade, not `web_app` private
functions. Later phases will move implementation from `web_app.py` behind
the facade without changing bot/UI callers.

## Runtime Data

`data/` is runtime storage, not library code. It can be very large and should
not be treated as part of the Python package. Reports belong in `reports/`.

## Entry Points

- macOS app: `run_oracle_dota.py`
- Telegram bot: `run_oracle_bot.py` or `oracle-dota-bot`
- CLI: `python3 -m oracle_dota ...` or `oracle-dota`

## Refactor Phases

1. Add service facade and dependency manifest. Done.
2. Move match loading from `web_app.py` to `services/matches.py`. Done.
3. Move prediction orchestration from `web_app.py` to `services/prediction.py`. Done.
4. Move post-match review endpoint logic to `services/review.py`. Done.
5. Remove legacy prediction/review duplicates from `web_app.py`. Done.
6. Move the embedded HTML template from `web_app.py` to `interfaces/web/templates/app.html`. Done.
7. Split the web template into static JS and CSS assets. Done.
8. Move HTTP routing from `web_app.py` to `interfaces/web/server.py`. Done.
9. Move match detail, lineup parsing, and live/PandaScore payload helpers to `services/matches.py`. Done.
10. Move database update/export/source-manager helpers from `web_app.py` to `services/runtime.py`. Done.
11. Keep `web_app.py` as a small launcher and backward-compatible import facade. Done.
12. Split `tests/test_predictor.py` by layer.
