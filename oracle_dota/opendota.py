from __future__ import annotations

import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from typing import Any

from .models import MatchRecord, ProMatchRecord, TeamProfile


class OpenDotaError(RuntimeError):
    pass


class OpenDotaClient:
    base_url = "https://api.opendota.com/api"

    def __init__(
        self,
        cache_dir: str | Path = ".oracle_cache/opendota",
        cache_ttl_seconds: int = 21_600,
        use_cache: bool = True,
        request_timeout_seconds: int = 20,
        api_key: str | None = None,
        min_request_interval_seconds: float | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_ttl_seconds = cache_ttl_seconds
        self.use_cache = use_cache
        self.request_timeout_seconds = request_timeout_seconds
        # API-ключ снимает дневной лимит 2000 и поднимает рейт до 1200/мин.
        # Берём из аргумента или из переменной окружения OPENDOTA_API_KEY.
        self.api_key = api_key or os.environ.get("OPENDOTA_API_KEY") or None
        # Вежливая пауза между сетевыми запросами, чтобы не ловить HTTP 429.
        # Без ключа лимит ~60/мин -> 1.1с; с ключом 1200/мин -> 0.06с.
        if min_request_interval_seconds is None:
            min_request_interval_seconds = 0.06 if self.api_key else 1.1
        self.min_request_interval_seconds = max(0.0, min_request_interval_seconds)
        self._last_request_at = 0.0

    def get_team_profile(
        self,
        team_id: int,
        limit: int = 50,
        display_name: str | None = None,
    ) -> TeamProfile:
        matches_payload = self._get_json(f"/teams/{team_id}/matches")
        raw_matches = matches_payload[:limit]
        matches = [self._parse_team_match(team_id, item) for item in raw_matches]
        inferred_name = display_name or self._infer_team_name(team_id, matches)
        return TeamProfile(team_id=team_id, name=inferred_name, matches=matches)

    def get_pro_matches(
        self,
        limit: int = 50,
        *,
        min_start_time: int | None = None,
        on_page: Any | None = None,
    ) -> list[ProMatchRecord]:
        """Собрать pro-матчи с пагинацией через ?less_than_match_id=.

        Эндпоинт /proMatches отдаёт максимум ~100 матчей за запрос, поэтому
        для больших баз идём страницами от свежих к старым: каждый раз
        просим матчи старше самого старого id с предыдущей страницы.

        - limit: сколько валидных матчей нужно (потолок выборки);
        - min_start_time: остановиться, дойдя до матчей старше этой даты;
        - on_page: необязательный колбэк(progress: int) для индикации прогресса.
        """
        collected: list[ProMatchRecord] = []
        seen_ids: set[int] = set()
        less_than: int | None = None

        while len(collected) < limit:
            path = "/proMatches"
            if less_than is not None:
                path = f"/proMatches?less_than_match_id={less_than}"
            payload = self._get_json(path)
            if not payload:
                break  # история закончилась

            oldest_id: int | None = None
            reached_floor = False
            for item in payload:
                record = self._parse_pro_match(item)
                if record.match_id <= 0:
                    continue
                oldest_id = record.match_id if oldest_id is None else min(oldest_id, record.match_id)
                if record.match_id in seen_ids:
                    continue
                seen_ids.add(record.match_id)
                if min_start_time is not None and record.start_time and record.start_time < min_start_time:
                    reached_floor = True
                    continue
                if record.radiant_team_id > 0 and record.dire_team_id > 0 and record.start_time > 0:
                    collected.append(record)
                    if len(collected) >= limit:
                        break

            if on_page is not None:
                on_page(len(collected))
            if len(payload) < 100:
                break
            if reached_floor or oldest_id is None or oldest_id == less_than:
                break  # дошли до даты-границы или не сдвинулись — выходим без зацикливания
            less_than = oldest_id

        return collected[:limit]

    def run_explorer(self, sql: str) -> list[dict]:
        """Выполнить произвольный SQL через /explorer и вернуть строки.

        Эндпоинт гоняет SQL по PostgreSQL OpenDota и отдаёт тысячи строк за
        один запрос — так драфты и составы тянутся пачками, без десятков
        тысяч обращений к /matches/{id}.
        """
        query = urlencode({"sql": " ".join(sql.split())})
        payload = self._get_payload(f"/explorer?{query}")
        if not isinstance(payload, dict):
            raise OpenDotaError("OpenDota /explorer вернул неожиданный формат: ожидался объект с rows.")
        error = payload.get("err")
        if error:
            raise OpenDotaError(f"OpenDota /explorer SQL error: {error}")
        rows = payload.get("rows")
        if not isinstance(rows, list):
            return []
        return [row for row in rows if isinstance(row, dict)]

    def get_match_detail(self, match_id: int) -> dict:
        payload = self._get_payload(f"/matches/{match_id}")
        if not isinstance(payload, dict):
            raise OpenDotaError(f"OpenDota вернул неожиданный формат для /matches/{match_id}: ожидался объект.")
        return payload

    def get_live_matches(self) -> list[dict]:
        return self._get_json("/live", attempts=2)

    def get_player_heroes(self, account_id: int) -> list[dict]:
        if account_id <= 0:
            return []
        return self._get_json(f"/players/{account_id}/heroes", attempts=1)

    def _get_json(self, path: str, *, attempts: int = 3) -> list[dict]:
        payload = self._get_payload(path, attempts=attempts)
        if not isinstance(payload, list):
            raise OpenDotaError(f"OpenDota вернул неожиданный формат для {self.base_url}{path}: ожидался список.")
        return payload

    def _get_payload(self, path: str, *, attempts: int = 3) -> Any:
        if self.use_cache:
            cached = self._read_cache(path)
            if cached is not None:
                return cached

        # api_key добавляем только в реальный URL, не в ключ кэша,
        # чтобы кэш-файлы не зависели от ключа и не утекали наружу.
        url = f"{self.base_url}{path}"
        if self.api_key:
            sep = "&" if "?" in path else "?"
            url = f"{url}{sep}api_key={self.api_key}"
        request = Request(url, headers={"User-Agent": "oracle-dota/0.1"})
        last_error: OpenDotaError | None = None
        payload: str | None = None
        for attempt in range(attempts):
            try:
                self._respect_rate_limit()
                with urlopen(request, timeout=self.request_timeout_seconds) as response:
                    payload = response.read().decode("utf-8")
                break
            except HTTPError as exc:
                last_error = OpenDotaError(_http_error_message(url, exc.code))
                if exc.code < 500 and exc.code != 429:
                    break
            except URLError as exc:
                last_error = OpenDotaError(f"OpenDota временно недоступен: не удалось открыть {url}: {exc.reason}")
            except TimeoutError:
                last_error = OpenDotaError(f"OpenDota временно недоступен: запрос слишком долго выполнялся: {url}")
            if attempt < attempts - 1:
                time.sleep(0.7 * (attempt + 1))

        if payload is None and last_error is not None:
            if self.use_cache:
                stale = self._read_cache(path, allow_stale=True)
                if stale is not None:
                    return stale
            raise last_error
        if payload is None:
            raise OpenDotaError(f"OpenDota временно недоступен: {url}")

        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise OpenDotaError(f"OpenDota вернул повреждённый JSON: {url}") from exc

        if self.use_cache:
            self._write_cache(path, parsed)
        return parsed

    def _respect_rate_limit(self) -> None:
        if self.min_request_interval_seconds <= 0:
            return
        elapsed = time.time() - self._last_request_at
        wait = self.min_request_interval_seconds - elapsed
        if wait > 0:
            time.sleep(wait)
        self._last_request_at = time.time()

    def _read_cache(self, path: str, *, allow_stale: bool = False) -> Any | None:
        cache_file = self._cache_path(path)
        if not cache_file.exists():
            return None
        if self.cache_ttl_seconds >= 0 and not allow_stale:
            age_seconds = time.time() - cache_file.stat().st_mtime
            if age_seconds > self.cache_ttl_seconds:
                return None
        try:
            with cache_file.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return None
        if isinstance(payload, list | dict):
            return payload
        return None

    def _write_cache(self, path: str, payload: Any) -> None:
        cache_file = self._cache_path(path)
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with cache_file.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle)
        except OSError:
            return

    def _cache_path(self, path: str) -> Path:
        safe = path.strip("/").replace("/", "__")
        for token in ("?", "=", "&", " "):
            safe = safe.replace(token, "_")
        # /explorer SQL длинный — укорачиваем хвост хэшем, чтобы имя файла не разрослось.
        if len(safe) > 120:
            import hashlib

            digest = hashlib.sha1(safe.encode("utf-8")).hexdigest()[:16]
            safe = f"{safe[:80]}_{digest}"
        return self.cache_dir / f"{safe or 'root'}.json"

    def _parse_team_match(self, team_id: int, item: dict) -> MatchRecord:
        radiant = bool(item.get("radiant", False))
        radiant_win = bool(item.get("radiant_win", False))
        won = radiant == radiant_win
        return MatchRecord(
            match_id=int(item.get("match_id", 0)),
            team_id=team_id,
            team_name=str(item.get("team_name") or f"Team {team_id}"),
            opposing_team_id=item.get("opposing_team_id"),
            opposing_team_name=item.get("opposing_team_name"),
            radiant=radiant,
            won=won,
            duration_seconds=int(item.get("duration", 0) or 0),
            start_time=int(item.get("start_time", 0) or 0),
        )

    def _parse_pro_match(self, item: dict) -> ProMatchRecord:
        radiant_team_id = int(item.get("radiant_team_id", 0) or 0)
        dire_team_id = int(item.get("dire_team_id", 0) or 0)
        return ProMatchRecord(
            match_id=int(item.get("match_id", 0) or 0),
            radiant_team_id=radiant_team_id,
            dire_team_id=dire_team_id,
            radiant_name=str(item.get("radiant_name") or f"Team {radiant_team_id}"),
            dire_name=str(item.get("dire_name") or f"Team {dire_team_id}"),
            radiant_win=bool(item.get("radiant_win", False)),
            duration_seconds=int(item.get("duration", 0) or 0),
            start_time=int(item.get("start_time", 0) or 0),
        )

    def _infer_team_name(self, team_id: int, matches: list[MatchRecord]) -> str:
        for match in matches:
            if match.team_name and match.team_name != f"Team {team_id}":
                return match.team_name
        return f"Team {team_id}"


def _http_error_message(url: str, code: int) -> str:
    if code in {429, 500, 502, 503, 504, 522, 524}:
        return f"OpenDota временно недоступен: {url} вернул HTTP {code}"
    return f"{url} вернул HTTP {code}"
