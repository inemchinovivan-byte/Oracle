from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .services import load_current_matches, predict_from_payload


TELEGRAM_LIMIT = 3900


@dataclass(frozen=True)
class TelegramBotConfig:
    token: str
    match_limit: int = 12
    poll_timeout_seconds: int = 25
    history_limit: int = 40
    allowed_user_ids: frozenset[int] = frozenset()
    allowed_usernames: frozenset[str] = frozenset()

    @classmethod
    def from_env(cls) -> "TelegramBotConfig":
        dotenv = _read_dotenv(_default_env_path())
        token = (os.environ.get("TELEGRAM_BOT_TOKEN") or dotenv.get("TELEGRAM_BOT_TOKEN") or "").strip()
        if not token:
            raise RuntimeError("TELEGRAM_BOT_TOKEN не указан.")
        return cls(
            token=token,
            match_limit=_env_int("ORACLE_DOTA_BOT_MATCH_LIMIT", 12, dotenv),
            poll_timeout_seconds=_env_int("ORACLE_DOTA_BOT_POLL_TIMEOUT", 25, dotenv),
            history_limit=_env_int("ORACLE_DOTA_BOT_HISTORY_LIMIT", 40, dotenv),
            allowed_user_ids=_parse_allowed_user_ids(os.environ.get("ORACLE_DOTA_BOT_ALLOWED_USER_IDS") or dotenv.get("ORACLE_DOTA_BOT_ALLOWED_USER_IDS")),
            allowed_usernames=_parse_allowed_usernames(os.environ.get("ORACLE_DOTA_BOT_ALLOWED_USERNAMES") or dotenv.get("ORACLE_DOTA_BOT_ALLOWED_USERNAMES")),
        )


@dataclass(frozen=True)
class BotResponse:
    text: str
    reply_markup: dict[str, Any] | None = None


class TelegramApi:
    def __init__(self, token: str, timeout_seconds: int = 30) -> None:
        self.base_url = f"https://api.telegram.org/bot{token}"
        self.timeout_seconds = timeout_seconds

    def get_updates(self, offset: int | None, timeout: int) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {"timeout": timeout, "allowed_updates": json.dumps(["message", "callback_query"])}
        if offset is not None:
            payload["offset"] = offset
        data = self._request("getUpdates", payload)
        result = data.get("result")
        return result if isinstance(result, list) else []

    def send_message(self, chat_id: int, text: str, reply_markup: dict[str, Any] | None = None) -> None:
        chunks = _chunks(text, TELEGRAM_LIMIT)
        for index, chunk in enumerate(chunks):
            payload: dict[str, Any] = {
                "chat_id": chat_id,
                "text": chunk,
                "disable_web_page_preview": True,
            }
            if reply_markup is not None and index == len(chunks) - 1:
                payload["reply_markup"] = json.dumps(reply_markup, ensure_ascii=False)
            self._request("sendMessage", payload)

    def answer_callback_query(self, callback_query_id: str, text: str = "") -> None:
        payload = {"callback_query_id": callback_query_id}
        if text:
            payload["text"] = text
        self._request("answerCallbackQuery", payload)

    def _request(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = urlencode(payload).encode("utf-8")
        request = Request(
            f"{self.base_url}/{method}",
            data=body,
            headers={"Content-Type": "application/x-www-form-urlencoded", "User-Agent": "oracle-dota-bot/0.1"},
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except HTTPError as exc:
            raise RuntimeError(f"Telegram API error {exc.code}: {exc.read().decode('utf-8', errors='ignore')}") from exc
        except (TimeoutError, URLError) as exc:
            raise RuntimeError(f"Telegram API временно недоступен: {exc}") from exc
        data = json.loads(raw)
        if not data.get("ok"):
            raise RuntimeError(f"Telegram API вернул ошибку: {data}")
        return data


class OracleTelegramBot:
    def __init__(self, config: TelegramBotConfig, api: TelegramApi | None = None) -> None:
        self.config = config
        self.api = api or TelegramApi(config.token)
        self.matches_by_chat: dict[int, list[dict[str, Any]]] = {}

    def run_forever(self) -> None:
        offset: int | None = None
        while True:
            try:
                updates = self.api.get_updates(offset, self.config.poll_timeout_seconds)
                for update in updates:
                    offset = int(update.get("update_id", 0)) + 1
                    self._handle_update(update)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                print(f"bot error: {exc}", flush=True)
                time.sleep(3)

    def _handle_update(self, update: dict[str, Any]) -> None:
        callback = update.get("callback_query")
        if isinstance(callback, dict):
            self._handle_callback(callback)
            return
        message = update.get("message")
        if not isinstance(message, dict):
            return
        chat = message.get("chat")
        if not isinstance(chat, dict):
            return
        chat_id = int(chat.get("id", 0))
        user = message.get("from") if isinstance(message.get("from"), dict) else {}
        text = str(message.get("text") or "").strip()
        if chat_id == 0 or not text:
            return
        if not self._is_allowed(user):
            self.api.send_message(chat_id, "Доступ к этому боту закрыт.")
            return
        response = self.handle_text(chat_id, text)
        self.api.send_message(chat_id, response.text, response.reply_markup)

    def _handle_callback(self, callback: dict[str, Any]) -> None:
        callback_id = str(callback.get("id") or "")
        message = callback.get("message")
        chat = message.get("chat") if isinstance(message, dict) else None
        chat_id = int(chat.get("id", 0)) if isinstance(chat, dict) else 0
        user = callback.get("from") if isinstance(callback.get("from"), dict) else {}
        data = str(callback.get("data") or "").strip()
        if callback_id:
            self.api.answer_callback_query(callback_id)
        if chat_id == 0:
            return
        if not self._is_allowed(user):
            self.api.send_message(chat_id, "Доступ к этому боту закрыт.")
            return
        response = self.handle_callback(chat_id, data)
        self.api.send_message(chat_id, response.text, response.reply_markup)

    def _is_allowed(self, user: dict[str, Any]) -> bool:
        if not self.config.allowed_user_ids and not self.config.allowed_usernames:
            return True
        user_id = _safe_int(user.get("id"))
        username = _normalize_username(user.get("username"))
        if user_id and user_id in self.config.allowed_user_ids:
            return True
        return bool(username and username in self.config.allowed_usernames)

    def handle_text(self, chat_id: int, text: str) -> "BotResponse":
        command, args = _split_command(text)
        if command in {"/start", "/help"}:
            return BotResponse(help_text(), main_menu_keyboard())
        if command in {"/matches", "/refresh"}:
            return self.refresh_matches(chat_id, args)
        if command == "/predict":
            return self.predict(chat_id, args)
        if command.isdigit():
            return self.predict(chat_id, command)
        return BotResponse("Не понял команду.\n\n" + help_text(), main_menu_keyboard())

    def handle_callback(self, chat_id: int, data: str) -> "BotResponse":
        if data == "matches":
            return self.refresh_matches(chat_id)
        if data == "help":
            return BotResponse(help_text(), main_menu_keyboard())
        if data.startswith("predict:"):
            return self.predict(chat_id, data.split(":", 1)[1])
        return BotResponse("Не понял кнопку. Обнови список матчей.", main_menu_keyboard())

    def refresh_matches(self, chat_id: int, args: str = "") -> "BotResponse":
        limit = _bounded_int(args, self.config.match_limit, 1, 20)
        matches = load_current_matches(limit)
        self.matches_by_chat[chat_id] = matches
        return BotResponse(format_matches(matches), matches_keyboard(matches))

    def predict(self, chat_id: int, args: str = "") -> "BotResponse":
        index = _bounded_int(args, 1, 1, 99)
        matches = self.matches_by_chat.get(chat_id)
        if not matches:
            matches = load_current_matches(self.config.match_limit)
            self.matches_by_chat[chat_id] = matches
        if index > len(matches):
            return BotResponse(f"Матча #{index} нет в текущем списке. Нажми обновить.", main_menu_keyboard())
        match = matches[index - 1]
        try:
            payload = prediction_payload_from_match(match, self.config.history_limit)
        except ValueError as exc:
            return BotResponse(f"{format_match_line(index, match)}\n\nПредикт недоступен: {exc}", match_keyboard(index))
        try:
            prediction = predict_from_payload(payload)["prediction"]
        except Exception as exc:
            return BotResponse(f"{format_match_line(index, match)}\n\nНе удалось посчитать прогноз: {exc}", match_keyboard(index))
        return BotResponse(format_prediction_message(match, prediction), match_keyboard(index))


def prediction_payload_from_match(match: dict[str, Any], history_limit: int = 40) -> dict[str, Any]:
    if str(match.get("source_provider") or "").lower() == "pandascore":
        raise ValueError("PandaScore дал расписание, но его team id не равны OpenDota team id.")
    radiant_team_id = _safe_int(match.get("radiant_team_id"))
    dire_team_id = _safe_int(match.get("dire_team_id"))
    if radiant_team_id <= 0 or dire_team_id <= 0:
        raise ValueError("нет OpenDota team id для обеих команд")
    return {
        "team_a_id": radiant_team_id,
        "team_b_id": dire_team_id,
        "team_a_name": str(match.get("radiant_name") or f"Team {radiant_team_id}"),
        "team_b_name": str(match.get("dire_name") or f"Team {dire_team_id}"),
        "side_a": "radiant",
        "limit": history_limit,
        "match_id": _safe_int(match.get("match_id")),
        "lineups": match.get("lineups"),
        "target_start_time": _safe_int(match.get("start_time")),
        "league_id": _safe_int(match.get("league_id")),
        "series_type": f"series {_safe_int(match.get('series_id'))}" if _safe_int(match.get("series_id")) else "",
        "radiant_team_id": radiant_team_id,
        "dire_team_id": dire_team_id,
        "match_status": str(match.get("status") or ""),
        "use_elo": True,
        "ai_settings": {"enabled": False, "mock_mode": True},
        "external_context": [],
    }


def format_matches(matches: list[dict[str, Any]]) -> str:
    if not matches:
        return "Матчи не найдены. Попробуй /refresh позже."
    lines = ["Текущие и ближайшие матчи:", ""]
    for index, match in enumerate(matches, start=1):
        lines.append(format_match_line(index, match))
    lines.append("")
    lines.append("Предикт: /predict 1")
    return "\n".join(lines)


def main_menu_keyboard() -> dict[str, Any]:
    return {
        "inline_keyboard": [
            [{"text": "Матчи", "callback_data": "matches"}, {"text": "Помощь", "callback_data": "help"}],
        ]
    }


def matches_keyboard(matches: list[dict[str, Any]], limit: int = 8) -> dict[str, Any]:
    rows: list[list[dict[str, str]]] = []
    for index, match in enumerate(matches[:limit], start=1):
        label = _short_match_button(index, match)
        rows.append([{"text": label, "callback_data": f"predict:{index}"}])
    rows.append([{"text": "Обновить", "callback_data": "matches"}, {"text": "Помощь", "callback_data": "help"}])
    return {"inline_keyboard": rows}


def match_keyboard(index: int) -> dict[str, Any]:
    return {
        "inline_keyboard": [
            [{"text": "Пересчитать", "callback_data": f"predict:{index}"}, {"text": "К списку", "callback_data": "matches"}],
            [{"text": "Помощь", "callback_data": "help"}],
        ]
    }


def _short_match_button(index: int, match: dict[str, Any]) -> str:
    team_a = str(match.get("radiant_name") or "Team A")
    team_b = str(match.get("dire_name") or "Team B")
    status = _status_label(str(match.get("status") or ""))
    return f"{index}. {status}: {_clip(team_a, 14)} vs {_clip(team_b, 14)}"


def format_match_line(index: int, match: dict[str, Any]) -> str:
    status = _status_label(str(match.get("status") or ""))
    source = str(match.get("source") or "источник неизвестен")
    team_a = str(match.get("radiant_name") or "Team A")
    team_b = str(match.get("dire_name") or "Team B")
    score = _score_text(match)
    draft = "драфт есть" if ((match.get("current_map") or {}).get("draft_complete") or _lineups_full(match.get("lineups"))) else "драфт неполный"
    return f"{index}. {status} · {team_a} vs {team_b} · {score} · {draft} · {source}"


def format_prediction_message(match: dict[str, Any], prediction: dict[str, Any]) -> str:
    team_a = str(prediction.get("team_a") or match.get("radiant_name") or "Team A")
    team_b = str(prediction.get("team_b") or match.get("dire_name") or "Team B")
    prob_a = float(prediction.get("team_a_probability") or 0.5)
    prob_b = float(prediction.get("team_b_probability") or 0.5)
    leader = team_a if prob_a >= prob_b else team_b
    leader_prob = max(prob_a, prob_b)
    lines = [
        f"{team_a} vs {team_b}",
        f"Прогноз: {leader} {leader_prob * 100:.1f}%",
        f"{team_a}: {prob_a * 100:.1f}% · {team_b}: {prob_b * 100:.1f}%",
        f"Уверенность: {prediction.get('confidence') or 'нет данных'}",
        f"Режим: {prediction.get('prediction_mode') or 'unknown'}",
    ]
    market = _market_line(prediction)
    if market:
        lines.append(market)
    factors = _top_factors(prediction)
    if factors:
        lines.extend(["", "Главные факторы:", *factors])
    risks = _risks(prediction)
    if risks:
        lines.extend(["", "Риски:", *risks])
    lines.append("")
    lines.append("Это вероятность модели, не гарантия результата.")
    return "\n".join(lines)


def help_text() -> str:
    return (
        "Oracle Dota Bot\n\n"
        "/matches - показать live/ближайшие матчи\n"
        "/matches 15 - показать до 15 матчей\n"
        "/predict 1 - посчитать прогноз по матчу из списка\n"
        "/refresh - обновить список\n\n"
        "Можно просто отправить номер матча, например: 1"
    )


def _top_factors(prediction: dict[str, Any]) -> list[str]:
    rows = [row for row in prediction.get("criteria") or [] if isinstance(row, dict) and row.get("available", True)]
    rows = [row for row in rows if abs(float(row.get("advantage") or 0.0)) >= 0.025 and not _is_informational(row)]
    rows.sort(key=lambda row: abs(float(row.get("contribution") or 0.0)), reverse=True)
    result: list[str] = []
    for row in rows[:5]:
        label = str(row.get("label") or row.get("key") or "Фактор")
        a = float(row.get("team_a_percent") or 0.0)
        b = float(row.get("team_b_percent") or 0.0)
        result.append(f"- {label}: {a:.1f}% / {b:.1f}%")
    return result


def _risks(prediction: dict[str, Any]) -> list[str]:
    result: list[str] = []
    quality = prediction.get("data_quality") or {}
    if isinstance(quality, dict):
        for item in quality.get("blocking_issues") or []:
            result.append(f"- {item}")
        for item in (quality.get("missing_data") or [])[:3]:
            result.append(f"- Не хватает: {item}")
    for criterion in prediction.get("criteria") or []:
        if isinstance(criterion, dict) and not criterion.get("available", True):
            result.append(f"- {criterion.get('label') or criterion.get('key')}: нет данных")
    for note in (prediction.get("notes") or [])[:2]:
        result.append(f"- {note}")
    return result[:6]


def _market_line(prediction: dict[str, Any]) -> str:
    snapshot = prediction.get("market_snapshot")
    if isinstance(snapshot, dict) and snapshot.get("odds_a") and snapshot.get("odds_b"):
        return f"Рынок: {float(snapshot['odds_a']):.2f} / {float(snapshot['odds_b']):.2f}"
    return ""


def _score_text(match: dict[str, Any]) -> str:
    current = match.get("current_map") if isinstance(match.get("current_map"), dict) else {}
    radiant = current.get("radiant_score", match.get("radiant_score"))
    dire = current.get("dire_score", match.get("dire_score"))
    duration = _safe_int(current.get("duration_seconds", match.get("duration_seconds")))
    if radiant is None or dire is None:
        return _duration_text(duration) if duration else "счет неизвестен"
    return f"{radiant}:{dire}" + (f", {_duration_text(duration)}" if duration else "")


def _duration_text(seconds: int) -> str:
    minutes = max(0, seconds) // 60
    return f"{minutes} мин"


def _status_label(status: str) -> str:
    if status == "live":
        return "live"
    if status == "soon":
        return "скоро"
    return "недавний"


def _lineups_full(lineups: Any) -> bool:
    if not isinstance(lineups, dict):
        return False
    radiant = lineups.get("radiant") if isinstance(lineups.get("radiant"), dict) else {}
    dire = lineups.get("dire") if isinstance(lineups.get("dire"), dict) else {}
    return len(radiant.get("hero_ids") or []) == 5 and len(dire.get("hero_ids") or []) == 5


def _clip(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: max(1, limit - 1)].rstrip() + "…"


def _is_informational(row: dict[str, Any]) -> bool:
    return str(row.get("key") or "") in {"experience", "draft_completeness", "lane_data"}


def _split_command(text: str) -> tuple[str, str]:
    parts = text.strip().split(maxsplit=1)
    command = parts[0].split("@", 1)[0].lower() if parts else ""
    args = parts[1].strip() if len(parts) > 1 else ""
    return command, args


def _bounded_int(value: Any, default: int, low: int, high: int) -> int:
    parsed = _safe_int(str(value).strip().split(maxsplit=1)[0] if str(value or "").strip() else "")
    if parsed <= 0:
        parsed = default
    return max(low, min(high, parsed))


def _safe_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _env_int(name: str, default: int, dotenv: dict[str, str] | None = None) -> int:
    value = _safe_int(os.environ.get(name) or (dotenv or {}).get(name))
    return value if value > 0 else default


def _parse_allowed_user_ids(value: str | None) -> frozenset[int]:
    ids = {_safe_int(part.strip()) for part in str(value or "").replace(";", ",").split(",")}
    return frozenset(user_id for user_id in ids if user_id > 0)


def _parse_allowed_usernames(value: str | None) -> frozenset[str]:
    return frozenset(
        username
        for username in (_normalize_username(part) for part in str(value or "").replace(";", ",").split(","))
        if username
    )


def _normalize_username(value: Any) -> str:
    return str(value or "").strip().lstrip("@").lower()


def _default_env_path() -> Path:
    return Path(__file__).resolve().parent.parent / ".env"


def _read_dotenv(path: str | Path) -> dict[str, str]:
    result: dict[str, str] = {}
    path = Path(path)
    if not path.exists():
        return result
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        result[key.strip()] = value.strip().strip('"').strip("'")
    return result


def _chunks(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    rest = text
    while len(rest) > limit:
        split_at = rest.rfind("\n", 0, limit)
        if split_at < 1:
            split_at = limit
        chunks.append(rest[:split_at])
        rest = rest[split_at:].lstrip()
    if rest:
        chunks.append(rest)
    return chunks


def main() -> int:
    try:
        bot = OracleTelegramBot(TelegramBotConfig.from_env())
    except RuntimeError as exc:
        print(f"Не удалось запустить Telegram bot: {exc}", flush=True)
        print('Создайте бота через BotFather и запустите: export TELEGRAM_BOT_TOKEN="..."', flush=True)
        return 2
    print("Oracle Dota Telegram bot started.", flush=True)
    bot.run_forever()
    return 0
