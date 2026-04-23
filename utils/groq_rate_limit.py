"""
Groq rate-limit handling: RPM / TPM errors → wait (default 60s) then retry.

Used by:
- `litellm.completion` patch (CrewAI agents → Groq via LiteLLM)
- `ChatGroqWithRateLimitRetry` (LangChain tools → Groq SDK)
- `crew._run_crew_with_retry` (full-crew fallback)
"""

from __future__ import annotations

import os
import re
import time
import asyncio
from collections.abc import Awaitable, Callable, Iterator
from typing import Any, TypeVar

T = TypeVar("T")

# Minimum wait after a rate-limit hit (aligns with RPM/TPM windows resetting per minute).
_DEFAULT_MIN_WAIT = 60.0
_MIN_WAIT = float(os.getenv("GROQ_RATE_LIMIT_WAIT_SECONDS", str(_DEFAULT_MIN_WAIT)))
_MAX_ATTEMPTS = int(os.getenv("GROQ_RATE_LIMIT_MAX_RETRIES", "25"))

_litellm_patch_applied = False
_original_litellm_completion: Callable[..., Any] | None = None


def _try_parse_groq_seconds_from_message(error_text: str) -> float | None:
    """Parse 'Please try again in 18.48s' style hints from Groq / LiteLLM."""
    m = re.search(r"try again in ([\d.]+)\s*s", error_text, re.IGNORECASE)
    if m:
        return float(m.group(1))
    m2 = re.search(r"retry_after[=:]\s*([\d.]+)", error_text, re.IGNORECASE)
    if m2:
        return float(m2.group(1))
    return None


def compute_wait_seconds(exc: BaseException | None = None) -> float:
    """
    Seconds to sleep before retrying. At least GROQ_RATE_LIMIT_WAIT_SECONDS (default 60),
    unless the API message suggests a longer wait.
    """
    extra = 2.0  # small buffer
    if exc is None:
        return _MIN_WAIT + extra
    parsed = _try_parse_groq_seconds_from_message(str(exc))
    if parsed is not None:
        return max(_MIN_WAIT, parsed + extra)
    return _MIN_WAIT + extra


def is_groq_rate_limit_error(exc: BaseException) -> bool:
    """True if this exception indicates Groq RPM/TPM (or similar) throttling."""
    try:
        from groq import RateLimitError as GroqRateLimitError
    except ImportError:
        GroqRateLimitError = ()  # type: ignore[misc,assignment]

    if isinstance(exc, GroqRateLimitError):
        return True

    try:
        from litellm.exceptions import RateLimitError as LiteLLMRateLimitError
    except ImportError:
        LiteLLMRateLimitError = ()  # type: ignore[misc,assignment]

    if isinstance(exc, LiteLLMRateLimitError):
        return True

    try:
        import openai

        if isinstance(exc, openai.RateLimitError):
            return True
    except ImportError:
        pass

    code = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if code == 429:
        return True

    response = getattr(exc, "response", None)
    if response is not None:
        rcode = getattr(response, "status_code", None)
        if rcode == 429:
            return True

    lowered = str(exc).lower()
    if "rate_limit" in lowered or "rate limit" in lowered:
        return True
    if "too many requests" in lowered:
        return True
    if "tokens per minute" in lowered or "requests per minute" in lowered:
        return True
    if "429" in lowered and ("rate" in lowered or "limit" in lowered or "too many" in lowered):
        return True
    return False


def sleep_for_rate_limit(exc: BaseException | None = None) -> None:
    wait = compute_wait_seconds(exc)
    time.sleep(wait)


def retry_groq_call(fn: Callable[[], T]) -> T:
    """Run fn; on Groq rate limit, sleep then retry until max attempts."""
    for attempt in range(_MAX_ATTEMPTS):
        try:
            return fn()
        except Exception as e:
            if not is_groq_rate_limit_error(e):
                raise
            if attempt >= _MAX_ATTEMPTS - 1:
                raise
            sleep_for_rate_limit(e)
    raise RuntimeError("retry_groq_call: exhausted without return")


async def async_retry_groq_call(fn: Callable[[], Awaitable[T]]) -> T:
    """Async variant for LangChain ainvoke."""
    for attempt in range(_MAX_ATTEMPTS):
        try:
            return await fn()
        except Exception as e:
            if not is_groq_rate_limit_error(e):
                raise
            if attempt >= _MAX_ATTEMPTS - 1:
                raise
            await asyncio.sleep(compute_wait_seconds(e))
    raise RuntimeError("async_retry_groq_call: exhausted without return")


def _completion_model(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str | None:
    m = kwargs.get("model")
    if m is not None:
        return str(m)
    if args and isinstance(args[0], str):
        return args[0]
    return None


def _should_patch_completion(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    model = _completion_model(args, kwargs)
    if not model:
        return False
    return model.lower().startswith("groq/")


def _patched_litellm_completion(*args: Any, **kwargs: Any) -> Any:
    assert _original_litellm_completion is not None
    if not _should_patch_completion(args, kwargs):
        return _original_litellm_completion(*args, **kwargs)

    stream = bool(kwargs.get("stream", False))
    if not stream:
        return retry_groq_call(lambda: _original_litellm_completion(*args, **kwargs))

    def stream_gen() -> Iterator[Any]:
        attempts = 0
        while attempts < _MAX_ATTEMPTS:
            try:
                iterator = _original_litellm_completion(*args, **kwargs)
                for chunk in iterator:
                    yield chunk
                return
            except Exception as e:
                if not is_groq_rate_limit_error(e):
                    raise
                attempts += 1
                if attempts >= _MAX_ATTEMPTS:
                    raise
                sleep_for_rate_limit(e)

    return stream_gen()


def apply_litellm_completion_patch() -> None:
    """Monkey-patch litellm.completion once so CrewAI Groq calls retry after rate limits."""
    global _litellm_patch_applied, _original_litellm_completion
    if _litellm_patch_applied:
        return
    import litellm

    _original_litellm_completion = litellm.completion
    litellm.completion = _patched_litellm_completion  # type: ignore[assignment]
    _litellm_patch_applied = True


def build_chat_groq_with_rate_limit_retry(**chat_kwargs: Any) -> Any:
    """
    LangChain ChatGroq that retries on RPM/TPM (Groq SDK), with the same wait policy
    as the LiteLLM patch.
    """
    from langchain_groq import ChatGroq

    class ChatGroqWithRateLimitRetry(ChatGroq):
        def invoke(self, input, config=None, **kwargs):  # type: ignore[no-untyped-def]
            return retry_groq_call(
                lambda: super(ChatGroqWithRateLimitRetry, self).invoke(
                    input, config=config, **kwargs
                )
            )

        async def ainvoke(self, input, config=None, **kwargs):  # type: ignore[no-untyped-def]
            return await async_retry_groq_call(
                lambda: super(ChatGroqWithRateLimitRetry, self).ainvoke(
                    input, config=config, **kwargs
                )
            )

    return ChatGroqWithRateLimitRetry(**chat_kwargs)
