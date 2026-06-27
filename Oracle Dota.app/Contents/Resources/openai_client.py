from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class OpenAIClientConfig:
    api_key: str
    model: str
    timeout: float = 60.0


class OpenAIClient:
    def __init__(self, config: OpenAIClientConfig) -> None:
        self.config = config

    def json_chat(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        if not self.config.api_key:
            raise ValueError("OpenAI API key is missing.")
        body = json.dumps({"model": self.config.model, "messages": messages, "response_format": {"type": "json_object"}}).encode("utf-8")
        request = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.config.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        content = payload["choices"][0]["message"]["content"]
        return json.loads(content)
