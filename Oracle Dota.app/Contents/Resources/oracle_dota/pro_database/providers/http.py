from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


Transport = Callable[[str, dict[str, str] | None, bytes | None, float], Any]


@dataclass(frozen=True)
class ProviderHttpConfig:
    timeout_seconds: float = 20.0
    retries: int = 3
    backoff_seconds: float = 0.7
    rate_limit_sleep_seconds: float = 0.0


class ProviderHttpError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class HttpJsonClient:
    def __init__(self, config: ProviderHttpConfig | None = None, transport: Transport | None = None) -> None:
        self.config = config or ProviderHttpConfig()
        self.transport = transport or _urlopen_transport

    def get(self, url: str, headers: dict[str, str] | None = None) -> Any:
        return self._request(url, headers=headers, body=None)

    def post_json(self, url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> Any:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", **(headers or {})}
        return self._request(url, headers=headers, body=body)

    def _request(self, url: str, headers: dict[str, str] | None, body: bytes | None) -> Any:
        last_error: Exception | None = None
        for attempt in range(self.config.retries):
            if self.config.rate_limit_sleep_seconds > 0:
                time.sleep(self.config.rate_limit_sleep_seconds)
            try:
                return self.transport(url, headers, body, self.config.timeout_seconds)
            except ProviderHttpError as exc:
                last_error = exc
                if exc.status_code is not None and exc.status_code < 500 and exc.status_code != 429:
                    break
            except Exception as exc:
                last_error = exc
            if attempt < self.config.retries - 1:
                time.sleep(self.config.backoff_seconds * (attempt + 1))
        if isinstance(last_error, ProviderHttpError):
            raise ProviderHttpError(str(last_error), status_code=last_error.status_code)
        raise ProviderHttpError(str(last_error or "provider request failed"))


def _urlopen_transport(url: str, headers: dict[str, str] | None, body: bytes | None, timeout: float) -> Any:
    request_headers = {"User-Agent": "OracleDota/0.2", "Accept": "application/json", **(headers or {})}
    request = Request(url, data=body, headers=request_headers, method="POST" if body else "GET")
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except HTTPError as exc:
        raise ProviderHttpError(f"HTTP {exc.code}: {url}", status_code=exc.code) from exc
    except URLError as exc:
        raise ProviderHttpError(f"Источник временно недоступен: {exc.reason}") from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProviderHttpError("Источник вернул поврежденный JSON.") from exc
