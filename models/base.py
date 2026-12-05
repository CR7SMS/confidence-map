"""Common interface for thin LLM clients.

Every provider client implements `generate()` and returns a `Generation`, so
confidence methods never touch provider SDKs directly.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


_RATE_LOCK = threading.Lock()  # guards ModelClient._last_call (only held for a timestamp update)


class QuotaExhausted(Exception):
    """Raised when the provider says we are out of quota (e.g. a daily 429).

    The runner catches this, stops cleanly, and prints a resume command.
    """


class TransientError(Exception):
    """Retryable failure (overload, 5xx, per-minute rate limit)."""


@dataclass
class Generation:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None  # includes reasoning/thinking tokens when reported
    reasoning_tokens: int | None = None
    latency_s: float | None = None
    model: str | None = None
    logprobs: list[dict[str, Any]] | None = None  # filled only if requested + supported
    extra: dict[str, Any] = field(default_factory=dict)

    def usage(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("text")
        d.pop("logprobs")
        return d


class ModelClient(ABC):
    """Base class. Subclasses implement `_generate_once`; retries live here."""

    provider: str = "base"
    supports_logprobs: bool = False  # can return per-token logprobs for the output
    supports_json_mode: bool = False  # provider-enforced JSON output

    def __init__(self, model: str, temperature: float | None = 0.0,
                 max_output_tokens: int = 1024, max_retries: int = 5,
                 min_interval_s: float = 0.0):
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_retries = max_retries
        self.min_interval_s = min_interval_s  # simple client-side rate limiting
        self._last_call = 0.0

    @abstractmethod
    def _generate_once(self, prompt: str, json_mode: bool, logprobs: bool,
                       temperature: float | None) -> Generation:
        # Subclasses that support `request_tag` (generate(..., request_tag=...)) also accept it as a keyword;
        # it is only passed when not None, so clients without it are unaffected.
        ...

    def generate(self, prompt: str, json_mode: bool = False, logprobs: bool = False,
                 temperature: float | None = None, request_tag: str | None = None) -> Generation:
        """One model call. `temperature` overrides the client default for this
        call only (used by sampling methods such as self-consistency).
        `request_tag` (default None = request unchanged) marks a repeat of an otherwise identical request so
        that request-hash caches (harness/batch.py) do not collapse it onto the first one; Anthropic sends it as
        Messages `metadata.user_id`, OpenAI-style clients ignore it (their temperature already differs)."""
        if logprobs and not self.supports_logprobs:
            raise NotImplementedError(f"{self.provider} client does not expose logprobs")
        temp = self.temperature if temperature is None else temperature
        last: Exception | None = None
        for attempt in range(self.max_retries):
            # Reserve the next call slot under a lock so --rpm holds globally across worker threads.
            with _RATE_LOCK:
                now = time.monotonic()
                slot = max(now, self._last_call + self.min_interval_s)
                self._last_call = slot
            if slot > now:
                time.sleep(slot - now)
            try:
                t0 = time.perf_counter()
                if request_tag is None:
                    gen = self._generate_once(prompt, json_mode, logprobs, temp)
                else:
                    gen = self._generate_once(prompt, json_mode, logprobs, temp, request_tag=request_tag)
                gen.latency_s = round(time.perf_counter() - t0, 3)
                gen.model = gen.model or self.model
                return gen
            except TransientError as e:
                last = e
                backoff = min(60, 5 * 2 ** attempt)
                print(f"    transient error ({str(e)[:120]}); retry {attempt + 1}/{self.max_retries} in {backoff}s")
                time.sleep(backoff)
        raise QuotaExhausted(f"gave up after {self.max_retries} retries: {last}")

    def describe(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "supports_logprobs": self.supports_logprobs,
        }


def classify_error(e: Exception) -> Exception:
    """Map an SDK exception to QuotaExhausted / TransientError / itself.

    Daily-quota 429s -> QuotaExhausted (stop and resume later).
    Per-minute 429s and 5xx/overload -> TransientError (back off and retry).
    """
    msg = str(e)
    low = msg.lower()
    is_429 = "429" in msg or "resource_exhausted" in low or "rate limit" in low or "rate_limit" in low
    if is_429:
        daily = any(s in low for s in ("perday", "per_day", "per day", "insufficient_quota"))
        if daily:
            return QuotaExhausted(msg[:2000])
        return TransientError(msg[:500])
    if any(s in low for s in ("503", "500", "502", "504", "unavailable", "overloaded", "timeout", "timed out", "connection")):
        return TransientError(msg[:500])
    # A bare "Error code: 403" with no error body (seen sporadically from the
    # OpenAI API, succeeds on retry) is treated as transient; a 403 with a
    # message (e.g. "not allowed to request logprobs") is a real error.
    if msg.strip().lower() == "error code: 403":
        return TransientError(msg)
    return e
