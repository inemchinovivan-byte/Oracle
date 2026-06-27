# Oracle Dota system test

- Status: partial
- Checks: 31
- OK: 18
- Warnings: 13
- Failures: 0

## Next actions
- Главный лимит production-прогноза: база меньше 10 000 матчей.
- Используется для enrichment, если ключ сохранен.
- Не используется как historical training source.
- Odds optional для historical training.
- Запустите обновление базы или тестовый сбор данных.
- Доберите минимум 10 000 pro-матчей, лучше 25 000+.
- Посмотрите причины исключений: обычно не хватает игроков, полного драфта, winner/start_time или ролей.
- Подключите источник picks/bans и повторите сбор details.
- Нужны match details с полным списком игроков.
- Подключите STRATZ и/или повторите обогащение ролей.
- Нужны lane fields из STRATZ/OpenDota parsed data.
- Подключите odds provider или примите, что market baseline пока не участвует.