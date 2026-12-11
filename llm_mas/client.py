from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import requests


DEFAULT_BASE_URL = "http://100.64.164.59:8000/v1"
DEFAULT_MODEL = "Qwen3.5-4B"


class LLMClient:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str = "EMPTY",
        base_url: str = DEFAULT_BASE_URL,
        cache_dir: str | os.PathLike[str] = "cache",
        usage_log: str | os.PathLike[str] = "logs/llm_usage.jsonl",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 90.0,
        max_retries: int = 3,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key must be non-empty; use 'EMPTY' for local vLLM")
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.usage_log = Path(usage_log)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_body = extra_body or {
            "chat_template_kwargs": {"enable_thinking": False}
        }

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.usage_log.parent.mkdir(parents=True, exist_ok=True)
        self._state_lock = threading.Lock()
        self._key_locks_lock = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        self._thread_local = threading.local()
        self.n_calls = 0
        self.n_hits = 0
        self.tok_in = 0
        self.tok_out = 0

    def _session(self) -> requests.Session:
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update(
                {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }
            )
            self._thread_local.session = session
        return session

    def _request_spec(
        self,
        messages: list[dict[str, str]],
        max_tokens: int | None,
    ) -> dict[str, Any]:
        return {
            "base_url": self.base_url,
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
            "extra_body": self.extra_body,
        }

    @staticmethod
    def _key(spec: dict[str, Any]) -> str:
        blob = json.dumps(spec, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _key_lock(self, key: str) -> threading.Lock:
        with self._key_locks_lock:
            return self._key_locks.setdefault(key, threading.Lock())

    @staticmethod
    def _read_cache(path: Path) -> str | None:
        try:
            with path.open("r", encoding="utf-8") as handle:
                record = json.load(handle)
            text = record["text"]
            return text if isinstance(text, str) else None
        except (OSError, json.JSONDecodeError, KeyError, UnicodeDecodeError):
            return None

    def chat(
        self,
        messages: list[dict[str, str]],
        tag: str = "",
        max_tokens: int | None = None,
        deadline: float | None = None,
    ) -> str:
        spec = self._request_spec(messages, max_tokens)
        key = self._key(spec)
        cache_path = self._cache_path(key)

        cached = self._read_cache(cache_path)
        if cached is not None:
            with self._state_lock:
                self.n_hits += 1
            return cached

        with self._key_lock(key):
            cached = self._read_cache(cache_path)
            if cached is not None:
                with self._state_lock:
                    self.n_hits += 1
                return cached

            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": spec["max_tokens"],
                **self.extra_body,
            }
            last_error: Exception | None = None
            started = time.perf_counter()
            for attempt in range(self.max_retries):
                remaining = None if deadline is None else deadline - time.perf_counter()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("LLM call skipped because the pipeline deadline expired")
                try:
                    response = self._session().post(
                        f"{self.base_url}/chat/completions",
                        json=payload,
                        timeout=(
                            self.timeout
                            if remaining is None
                            else max(0.001, min(self.timeout, remaining))
                        ),
                    )
                    response.raise_for_status()
                    body = response.json()
                    text = body["choices"][0]["message"].get("content") or ""
                    usage = body.get("usage") or {}
                    prompt_tokens = int(usage.get("prompt_tokens") or 0)
                    completion_tokens = int(usage.get("completion_tokens") or 0)
                    elapsed = time.perf_counter() - started
                    record = {
                        "text": text,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "model": self.model,
                        "base_url": self.base_url,
                        "temperature": self.temperature,
                        "max_tokens": spec["max_tokens"],
                        "extra_body": self.extra_body,
                        "reasoning_content": body["choices"][0]["message"].get(
                            "reasoning_content"
                        ),
                        "elapsed_seconds": elapsed,
                        "timestamp": time.time(),
                    }
                    temporary = cache_path.with_name(
                        f"{cache_path.name}.{uuid.uuid4().hex}.tmp"
                    )
                    with temporary.open("w", encoding="utf-8") as handle:
                        json.dump(record, handle, ensure_ascii=False)
                    os.replace(temporary, cache_path)

                    log_record = {
                        "cache_key": key,
                        "tag": tag,
                        **{k: record[k] for k in (
                            "prompt_tokens",
                            "completion_tokens",
                            "model",
                            "base_url",
                            "elapsed_seconds",
                            "timestamp",
                        )},
                    }
                    with self._state_lock:
                        self.n_calls += 1
                        self.tok_in += prompt_tokens
                        self.tok_out += completion_tokens
                        with self.usage_log.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(log_record, ensure_ascii=False) + "\n")
                    return text
                except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
                    last_error = exc
                    if attempt + 1 < self.max_retries:
                        delay = min(4.0, 2.0**attempt)
                        if deadline is not None:
                            remaining = deadline - time.perf_counter()
                            if remaining <= delay:
                                raise TimeoutError(
                                    "LLM retries stopped because the pipeline deadline expired"
                                ) from exc
                        time.sleep(delay)

            raise RuntimeError(
                f"LLM call failed after {self.max_retries} attempts: {last_error}"
            ) from last_error

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "calls": self.n_calls,
                "cache_hits": self.n_hits,
                "prompt_tokens": self.tok_in,
                "completion_tokens": self.tok_out,
                "model": self.model,
                "base_url": self.base_url,
            }
