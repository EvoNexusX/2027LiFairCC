from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import requests

from client import LLMClient


SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"
DEEPSEEK_MODEL = "deepseek-ai/DeepSeek-V3.2"
INPUT_YUAN_PER_MILLION = 4.0
OUTPUT_YUAN_PER_MILLION = 6.0
TRANSIENT_RETRY_COOLDOWN_SECONDS = 60.0


class DeepSeekBudgetExceeded(RuntimeError):
    pass


def _is_transient_api_failure(exc: BaseException) -> bool:
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(
            current,
            (TimeoutError, requests.Timeout, requests.ConnectionError),
        ):
            return True
        if isinstance(current, requests.HTTPError):
            status = (
                current.response.status_code
                if current.response is not None
                else None
            )
            return status in {408, 429} or (status is not None and status >= 500)
        current = current.__cause__ or current.__context__
    return False


def api_keys_from_environment() -> list[str]:
    keys = [
        os.environ.get(f"SILICONFLOW_API_KEY_{slot}", "").strip()
        for slot in range(1, 17)
    ]
    keys = [key for key in keys if key]
    if not keys:
        raise RuntimeError(
            "Set SILICONFLOW_API_KEY_1 (and optionally further numbered slots); "
            "keys are never stored in run artifacts."
        )
    return keys


class DualKeyCostGuardClient:

    def __init__(
        self,
        *,
        api_keys: list[str],
        usage_log: Path,
        cache_dir: Path,
        model: str = DEEPSEEK_MODEL,
        base_url: str = SILICONFLOW_BASE_URL,
        hard_cap_yuan: float = 80.0,
        prior_cost_yuan: float = 0.0,
    ) -> None:
        if not api_keys or any(not key for key in api_keys):
            raise ValueError("at least one non-empty SiliconFlow key is required")
        if hard_cap_yuan <= 1.0:
            raise ValueError("hard_cap_yuan must leave room for a final guarded call")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.usage_log = Path(usage_log)
        self.hard_cap_yuan = float(hard_cap_yuan)
        self.prior_cost_yuan = float(prior_cost_yuan)
        self._active_index = 0
        self._lock = threading.Lock()
        self._clients = [
            LLMClient(
                model=model,
                api_key=key,
                base_url=self.base_url,
                cache_dir=cache_dir,
                usage_log=self.usage_log,
                temperature=0.0,
                max_tokens=3072,
                timeout=240.0,
                max_retries=1,
                # SiliconFlow exposes this switch at the top level of the
                # OpenAI-compatible chat-completions request.
                extra_body={"enable_thinking": False},
            )
            for key in api_keys
        ]

    def _logged_tokens(self) -> tuple[int, int, int]:
        calls = prompt = completion = 0
        if not self.usage_log.exists():
            return calls, prompt, completion
        with self.usage_log.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                if (
                    item.get("model") == self.model
                    and str(item.get("base_url", "")).rstrip("/") == self.base_url
                ):
                    calls += 1
                    prompt += int(item.get("prompt_tokens", 0))
                    completion += int(item.get("completion_tokens", 0))
        return calls, prompt, completion

    def cost_report(self) -> dict[str, Any]:
        calls, prompt, completion = self._logged_tokens()
        invocation_cost = (
            prompt * INPUT_YUAN_PER_MILLION
            + completion * OUTPUT_YUAN_PER_MILLION
        ) / 1_000_000
        total = self.prior_cost_yuan + invocation_cost
        return {
            "currency": "CNY",
            "model": self.model,
            "pricing_assumption_yuan_per_million_tokens": {
                "input": INPUT_YUAN_PER_MILLION,
                "output": OUTPUT_YUAN_PER_MILLION,
            },
            "real_calls": calls,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "this_usage_log_cost_yuan": invocation_cost,
            "prior_gate_cost_yuan": self.prior_cost_yuan,
            "total_operator_cost_yuan": total,
            "hard_cap_yuan": self.hard_cap_yuan,
            "remaining_to_cap_yuan": max(0.0, self.hard_cap_yuan - total),
        }

    def _check_budget(self) -> None:
        # One yuan is reserved so a single long response cannot cross the hard cap.
        report = self.cost_report()
        if float(report["total_operator_cost_yuan"]) >= self.hard_cap_yuan - 1.0:
            raise DeepSeekBudgetExceeded(
                f"DeepSeek cost guard reached: {report['total_operator_cost_yuan']:.4f} "
                f"of {self.hard_cap_yuan:.2f} yuan"
            )

    def chat(
        self,
        messages: list[dict[str, str]],
        tag: str = "",
        max_tokens: int | None = None,
        deadline: float | None = None,
    ) -> str:
        with self._lock:
            self._check_budget()
            errors = []
            transient_slots = []
            for offset in range(len(self._clients)):
                index = (self._active_index + offset) % len(self._clients)
                try:
                    result = self._clients[index].chat(
                        messages,
                        tag=tag,
                        max_tokens=max_tokens,
                        deadline=deadline,
                    )
                    self._active_index = index
                    return result
                except (RuntimeError, TimeoutError) as exc:
                    detail = " ".join(str(exc).split())[:240]
                    errors.append(
                        f"round_1:key_slot_{index + 1}:{type(exc).__name__}:{detail}"
                    )
                    if _is_transient_api_failure(exc):
                        transient_slots.append(index)

            retry_allowed = bool(transient_slots)
            if deadline is not None:
                retry_allowed = (
                    retry_allowed
                    and deadline - time.perf_counter()
                    > TRANSIENT_RETRY_COOLDOWN_SECONDS
                )
            if retry_allowed:
                time.sleep(TRANSIENT_RETRY_COOLDOWN_SECONDS)
                self._check_budget()
                for index in transient_slots:
                    try:
                        result = self._clients[index].chat(
                            messages,
                            tag=tag,
                            max_tokens=max_tokens,
                            deadline=deadline,
                        )
                        self._active_index = index
                        return result
                    except (RuntimeError, TimeoutError) as exc:
                        detail = " ".join(str(exc).split())[:240]
                        errors.append(
                            f"round_2:key_slot_{index + 1}:"
                            f"{type(exc).__name__}:{detail}"
                        )
            raise RuntimeError(
                "all configured SiliconFlow key slots failed: " + ", ".join(errors)
            )

    def stats(self) -> dict[str, int]:
        totals = {"calls": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0}
        for client in self._clients:
            stats = client.stats()
            for key in totals:
                totals[key] += int(stats[key])
        return totals

    def verify_model_available(self) -> dict[str, Any]:
        errors = []
        for index, client in enumerate(self._clients):
            try:
                response = requests.get(
                    f"{self.base_url}/models",
                    headers={"Authorization": f"Bearer {client.api_key}"},
                    timeout=30,
                )
                response.raise_for_status()
                body = response.json()
                models = {
                    str(item.get("id"))
                    for item in body.get("data", [])
                    if isinstance(item, dict)
                }
                self._active_index = index
                return {
                    "requested_model": self.model,
                    "exact_model_id_present": self.model in models,
                    "model_count_returned": len(models),
                    "key_slot_used": index + 1,
                }
            except (requests.RequestException, ValueError) as exc:
                errors.append(f"key_slot_{index + 1}:{type(exc).__name__}")
        raise RuntimeError("SiliconFlow /models failed: " + ", ".join(errors))
