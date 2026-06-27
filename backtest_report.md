# Backtest Report

Отчет проверяет pre-draft, draft-in-progress и post-draft режимы отдельно. Все расчеты должны использовать только историю до start_time целевого матча.

## Общие результаты

## pre_draft
- Матчей: 1, пропущено: 0.
- Accuracy: 1.000.
- Log loss: 0.485.
- Brier score: 0.148.
- Calibration error: 0.384.
- Upset rate: 0.000.
- Favorite overconfidence rate: 0.000.

## draft_in_progress
- Матчей: 0, пропущено: 1.
- Accuracy: 0.000.
- Log loss: 0.000.
- Brier score: 0.000.
- Calibration error: 0.000.
- Upset rate: 0.000.
- Favorite overconfidence rate: 0.000.

## post_draft
- Матчей: 1, пропущено: 0.
- Accuracy: 1.000.
- Log loss: 0.485.
- Brier score: 0.148.
- Calibration error: 0.384.
- Upset rate: 0.000.
- Favorite overconfidence rate: 0.000.

## Baseline-сравнение

- Elo baseline: accuracy 1.000, log loss 0.422, Brier 0.118, calibration error 0.344.
- heuristic pre-draft model: accuracy 1.000, log loss 0.485, Brier 0.148, calibration error 0.384.
- heuristic post-draft model: accuracy 1.000, log loss 0.485, Brier 0.148, calibration error 0.384.
- Recent form baseline: accuracy 1.000, log loss 0.557, Brier 0.182, calibration error 0.427.
- Radiant baseline: accuracy 1.000, log loss 0.635, Brier 0.221, calibration error 0.470.

## Где модель переоценивает фаворитов
- Смотри `favorite_overconfidence_rate`: высокий показатель значит, что фавориты с вероятностью 60%+ проигрывают слишком часто.

## Где модель часто ошибается
- Ошибки чаще ожидаемы при низком Data Quality, неполном драфте, неизвестных заменах и отсутствии market odds.

## Где не хватает данных
- Player comfort, team comfort, точные линии и внешний контекст должны иметь timestamp до start_time целевого матча.

## Слабые признаки
- Признаки с низкой доступностью или нейтральным вкладом в большинстве матчей нужно снижать по весу или пересобирать.

## Рекомендации
- Запускать backtest на большем time-split наборе.
- Хранить snapshot каждого прогноза перед матчем.
- Сравнивать heuristic, ML и market baseline по log loss и calibration error, а не только по accuracy.
