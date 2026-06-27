# Oracle Dota baseline report

## Назначение

Oracle Dota / «Оракул» — локальное приложение для прогнозов матчей Dota 2. Оно собирает историю команд и данные матча, строит heuristic-прогноз победы, показывает вклад факторов и качество доступных данных. Цель проекта на текущем этапе — честный структурный прогноз без ML/ИИ и без переписывания существующей heuristic-модели.

## Текущая архитектура

- `oracle_dota/predictor.py` — центральная логика прогноза: собирает критерии, применяет веса, переводит итоговый score в вероятность, считает confidence и формирует результат.
- `oracle_dota/models.py` — основные dataclass-структуры: `MatchRecord`, `TeamProfile`, `Criterion`, `Prediction`, `PredictionContext`.
- `oracle_dota/opendota.py` — клиент OpenDota, кэширование, retry/stale-cache fallback, загрузка pro/live/team/player/match данных.
- `oracle_dota/features.py` — командные признаки: форма, momentum, сторона карты, объём истории, скорость закрытия, head-to-head.
- `oracle_dota/elo.py` — Elo-снимок и критерий силы команды.
- `oracle_dota/draft.py` — локальный draft-анализ: теги героев, сейвы/выживаемость, контрпики, полнота драфта.
- `oracle_dota/hero_stats.py` — построение и использование агрегированной статистики героев, пар и матчапов.
- `oracle_dota/context.py` — контекстные критерии: комфорт игроков на героях, стабильность состава, линии/роли, коэффициенты рынка.
- `oracle_dota/leakage.py` — фильтрация истории до target-матча и технический отчёт по утечкам.
- `oracle_dota/data_quality.py` — Data Quality Score и список проблем/рекомендаций.
- `oracle_dota/modes.py` — router режимов прогноза и заготовки моделей `PreDraftModel`, `DraftInProgressModel`, `PostDraftModel`, `LiveModelStub`, `PostMatchReviewStub`.
- `oracle_dota/backtest.py` — head-to-head и pro backtest.
- `oracle_dota/cli.py` и `oracle_dota/report.py` — CLI и текстовые отчёты.
- `oracle_dota/web_app.py` — локальный web-интерфейс внутри `.app`.

## Источники данных

- OpenDota `/proMatches` — список recent/pro матчей.
- OpenDota `/live` — live-матчи, live-драфт, игроки, счёт, league/team metadata.
- OpenDota `/teams/{team_id}/matches` — история команд.
- OpenDota `/matches/{match_id}` — детали матча, драфт, игроки, роли после появления данных.
- OpenDota `/players/{account_id}/heroes` — комфорт игрока на герое.
- Локальная база `data/hero_stats_patch.json`, если присутствует.
- Ручные decimal odds из web-интерфейса.

## Как строится прогноз

1. Web/CLI формирует `PredictionInput`.
2. Если доступен контекст target-матча, `predict_match` фильтрует историю команд через `filter_matches_before_target`.
3. `PredictionModeRouter` определяет режим: `pre_draft`, `draft_in_progress`, `post_draft`, `live_stub`, `post_match_review_stub`.
4. Собираются критерии командной истории, Elo, draft/context/market факторов.
5. Весовые коэффициенты применяются через `ModelConfig`.
6. Сумма `criterion.contribution` переводится в `model_probability`.
7. Итоговая вероятность дополнительно подтягивается к 50% через confidence/data completeness.
8. Отдельно рассчитываются `confidence`, `data_quality`, `prediction_mode`, `technical_warnings`, `leakage_report`.

Важно: `model_probability` и `confidence` теперь разделены. Итоговая `team_a_probability` — это probability после conservative shrink, а не уверенность модели.

## Факторы прогноза

- Сила команды / Elo.
- Текущая форма.
- Динамика последних матчей.
- Сторона карты.
- Информация по сбору данных.
- Скорость закрытия карт.
- Очные встречи.
- Драфт: драки 5 на 5.
- Драфт: контроль и инициация.
- Драфт: темп и давление.
- Драфт: сила в поздней игре.
- Драфт: Рошан и объекты.
- Драфт: сейвы и выживаемость.
- Драфт: защита базы.
- Драфт: контрпики.
- Hero stats: общий винрейт, синергия пар, матчапы.
- Комфорт игроков на героях.
- Стабильность состава.
- Информация по линиям и ролям.
- Коэффициенты рынка.

## Защита от утечки данных

Добавлена функция `filter_matches_before_target(matches, target_match_id=None, target_start_time=None, prediction_timestamp=None)`.

Она:
- исключает target match по `target_match_id`;
- исключает матчи с `start_time >= target_start_time`;
- исключает матчи после `prediction_timestamp`;
- не падает на матчах без `start_time`;
- возвращает `LeakageReport`.

Фильтрация применяется на входе `predict_match`, поэтому исторические признаки используют уже очищенный `TeamProfile`.

## Data Quality Score

Добавлен `DataQualityResult`:
- `score`;
- `level`;
- `warnings`;
- `blocking_issues`;
- `missing_data`;
- `recommendations`.

Учитываются:
- количество релевантных матчей команд;
- наличие target start time;
- результат leakage check;
- полнота драфта и составов;
- наличие hero stats;
- side statistics;
- head-to-head;
- market odds;
- patch metadata;
- свежесть истории.

## Prediction modes

- `pre_draft` — драфта нет, draft factors отключаются.
- `draft_in_progress` — драфт неполный, draft factors предварительные, confidence снижается.
- `post_draft` — полный драфт.
- `live_stub` — матч live, полноценная live-модель ещё не подключена.
- `post_match_review_stub` — матч завершён, режим разбора, не pre-match прогноз.

## Текущие тесты

Тесты находятся в `tests/test_predictor.py`.

Покрывают:
- базовую сумму вероятностей;
- наличие explainable criteria;
- отключение Elo;
- конфиги весов;
- draft-факторы;
- hero stats;
- player comfort / roster stability;
- leakage filtering;
- Data Quality Score;
- Prediction Mode Router;
- backtest;
- OpenDota cache/fallback;
- lineups parsing;
- live match normalization.

Последний запуск:

```text
python3 -m unittest discover -s tests
Ran 33 tests in 0.017s
OK
```

Компиляция:

```text
python3 -m compileall oracle_dota tests
OK
```

## Зафиксированные риски

- Возможная утечка прогнозируемого матча в историю команд: снижена через `filter_matches_before_target`, но зависит от наличия `target_start_time`.
- Возможная утечка будущих матчей: снижена через отсечку по `target_start_time` и `prediction_timestamp`.
- Отсутствие полноценной калибровки вероятностей: риск остаётся, web/результат явно предупреждает.
- Слабость ручных весов: риск остаётся, веса heuristic и требуют backtest-тюнинга.
- Неполнота данных OpenDota: риск остаётся, отражается в Data Quality и warnings.
- Риск уверенного прогноза на плохих данных: снижен через Data Quality Score, leakage report и confidence multiplier по режимам.
- Отсутствие полноценного Data Quality Score: закрыто базовой версией.
- Ограниченность текущего backtest: риск остаётся, особенно для draft-aware и patch-aware калибровки.
- Hero stats из локального файла не имеют встроенной target-time фильтрации внутри самого файла: нужен следующий этап с patch/time-aware dataset metadata.

## Изменено на этом этапе

- Добавлен `PredictionContext`.
- Добавлен leakage filter и `LeakageReport`.
- Добавлен `DataQualityResult` и оценка качества данных.
- Добавлен `PredictionModeRouter` и model stubs.
- `Prediction` расширен полями `model_probability`, `prediction_mode`, `data_quality`, `technical_warnings`, `leakage_report`.
- Web-интерфейс показывает режим, Data Quality, leakage status и технические предупреждения.
- Добавлены тесты для leakage, Data Quality, mode router и новых полей результата.

## Draft analytics layer

Добавлен структурный слой драфтовой аналитики без ИИ и ML:

- `data/hero_knowledge_base.json` — расширяемая база знаний героев. Для героя хранятся возможные/предпочтительные роли, сила по фазам, push/Roshan/wave clear, сейвы, контроль, мобильность, damage type, common counters и vulnerable_against. Неизвестный герой получает нейтральный fallback и warning.
- `oracle_dota/hero_knowledge_base.py` — загрузчик базы, fallback и поиск героя по имени/id.
- `oracle_dota/draft_analysis.py` — новый слой:
  - `DraftState`;
  - `HeroStatsByPatch`;
  - `PlayerHeroComfort`;
  - `TeamHeroComfort`;
  - `LaneMatchupAnalyzer`;
  - `HeroSynergyAnalyzer`;
  - `CounterpickAnalyzer`;
  - `WinConditionEngine`;
  - `build_draft_breakdown`.

### Как считается драфт

`DraftState` определяет полный/неполный драфт, known/possible roles, flex picks, missing roles и side assignment. Если роли неизвестны, анализ использует preferred/possible roles из hero knowledge base и снижает confidence через warnings.

### Как считаются линии

`LaneMatchupAnalyzer` оценивает:

- safe lane Radiant vs offlane Dire;
- safe lane Dire vs offlane Radiant;
- mid vs mid.

Учитываются lane pressure, kill threat, sustain, disable, escape, range/lane advantage, push, harass, rune control для mid и support rotation potential. При flex/неполных ролях confidence ниже.

### Как считается синергия

`HeroSynergyAnalyzer` считает lane/combo/teamfight/pickoff/push/Roshan/save synergy, damage/control balance, tempo coherence и scaling coherence. Он также создаёт warnings, например: много раннего темпа без tower damage, greedy cores без пространства, мало catch или wave clear.

### Как считаются контрпики

`CounterpickAnalyzer` использует common counters и vulnerable_against из базы знаний, а также общие ответы на BKB/control/save/dispel. Контрпики не дают огромный перевес автоматически: итоговый draft delta дополнительно ограничен и умножается на draft confidence.

### Как считаются win conditions

`WinConditionEngine` определяет preferred phase, key hero, main path to victory, failure condition, timing windows, comeback tools/high ground/Roshan dependency и scaling risk. Результат попадает в `draft_breakdown.win_conditions`.

### Draft breakdown в результате

`Prediction.to_dict()` теперь может содержать:

- `draft_score`;
- `hero_base_strength`;
- `lane_breakdown`;
- `synergy_breakdown`;
- `counter_breakdown`;
- `comfort_breakdown`;
- `win_conditions`;
- `draft_warnings`;
- `draft_confidence`;
- `pre_draft_probability`;
- `post_draft_probability`;
- `draft_probability_delta`;
- `main_reasons_for_delta`.

### Ограничения драфтового слоя

- Draft score пока heuristic и требует backtest.
- База знаний заполнена не для всех героев идеально; структура готова для постепенного расширения.
- TeamHeroComfort пока использует осторожный proxy через стабильность состава, пока нет отдельной истории team-hero-role до target time.
- Линии точнее, когда OpenDota отдаёт роли/lineups; при flex picks анализ снижает уверенность.
- Draft impact ограничен, чтобы без высокой confidence не менять прогноз экстремально.

## Следующий этап

- Сделать backtest полностью mode-aware и leakage-report-aware.
- Добавить patch-aware history filtering и metadata для hero stats.
- Разделить pre-match и live-модель: live сейчас честно помечен как `live_stub`.
- Добавить калибровку вероятностей на большем наборе матчей.
- Сохранять prediction audit trail: какие данные были доступны на момент прогноза.
- Расширять `hero_knowledge_base.json` и валидировать draft_breakdown через draft-aware backtest.
