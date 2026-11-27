"""Minimal Ollama HTTP client (standard library only, no extra dependency)."""
from __future__ import annotations

import json
import urllib.error
import urllib.request


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, url: str = "http://127.0.0.1:11434", timeout: float = 180.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _request(self, path: str, payload: dict | None = None, timeout: float | None = None) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(self.url + path, data=data, method="POST" if data else "GET",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise OllamaError(f"Ollama HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            raise OllamaError(f"Ollama not reachable at {self.url} ({e})") from e

    def models(self) -> list[str]:
        return [m.get("name", "") for m in self._request("/api/tags", timeout=5).get("models", [])]

    def check_ready(self, model: str) -> tuple[bool, str]:
        """(ok, message). Fast, so it can run before every analysis."""
        try:
            names = self.models()
        except OllamaError as e:
            return False, f"{e}. Start Ollama, or turn the AI judge off."
        wanted = model if ":" in model else f"{model}:latest"
        if model in names or wanted in names:
            return True, f"Ollama ready with {model}"
        return False, f"Model {model!r} isn't downloaded. Run: ollama pull {model}"

    def chat_json(self, model: str, system: str, user: str, schema: dict, *,
                  options: dict | None = None, keep_alive: str = "5m") -> dict:
        """One chat turn whose reply is forced to match `schema` (Ollama structured outputs)."""
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "format": schema,
            "stream": False,
            "options": {"temperature": 0, **(options or {})},
            "keep_alive": keep_alive,
        }
        reply = self._request("/api/chat", payload)
        content = reply.get("message", {}).get("content", "")
        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            raise OllamaError(f"Model returned invalid JSON: {content[:200]!r}") from e
