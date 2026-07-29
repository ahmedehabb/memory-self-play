"""Thread-safe round-robin pool for equivalent OpenAI-compatible endpoints."""

from __future__ import annotations

import threading
import time
from typing import Iterable

from openai import OpenAI


def parse_base_urls(base_urls: str | Iterable[str]) -> list[str]:
    """Return ordered, de-duplicated endpoint URLs.

    A comma-separated string keeps environment/launcher configuration simple.
    Endpoints are assumed to serve the same frozen model.
    """
    values = (
        base_urls.split(",")
        if isinstance(base_urls, str)
        else list(base_urls)
    )
    parsed = []
    for value in values:
        url = str(value).strip().rstrip("/")
        if url and url not in parsed:
            parsed.append(url)
    if not parsed:
        raise ValueError("at least one OpenAI-compatible base URL is required")
    return parsed


class RoundRobinOpenAI:
    """Shard independent requests across clients without duplicating calls."""

    def __init__(self, base_urls, *, api_key: str, timeout: float, max_retries: int):
        self.base_urls = parse_base_urls(base_urls)
        self.clients = [
            OpenAI(
                base_url=url,
                api_key=api_key,
                timeout=timeout,
                max_retries=max_retries,
            )
            for url in self.base_urls
        ]
        self._lock = threading.Lock()
        self._next_index = 0
        self._stats = [
            {
                "requests": 0,
                "errors": 0,
                "latency_seconds": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
            for _ in self.clients
        ]

    def chat_completion_create(self, **kwargs):
        with self._lock:
            index = self._next_index
            client = self.clients[index]
            self._next_index = (index + 1) % len(self.clients)
        started = time.monotonic()
        try:
            response = client.chat.completions.create(**kwargs)
        except Exception:
            with self._lock:
                if hasattr(self, "_stats"):
                    self._stats[index]["requests"] += 1
                    self._stats[index]["errors"] += 1
                    self._stats[index]["latency_seconds"] += time.monotonic() - started
            raise
        usage = getattr(response, "usage", None)
        with self._lock:
            if hasattr(self, "_stats"):
                self._stats[index]["requests"] += 1
                self._stats[index]["latency_seconds"] += time.monotonic() - started
                self._stats[index]["prompt_tokens"] += int(
                    getattr(usage, "prompt_tokens", 0) or 0
                )
                self._stats[index]["completion_tokens"] += int(
                    getattr(usage, "completion_tokens", 0) or 0
                )
        return response

    def snapshot_metrics(self) -> list[dict]:
        with self._lock:
            return [
                {"base_url": url, **dict(stats)}
                for url, stats in zip(self.base_urls, self._stats)
            ]

    def close(self):
        for client in self.clients:
            client.close()
