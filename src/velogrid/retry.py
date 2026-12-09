"""Wait-and-retry for TRANSIENT LLM errors (503 'high demand', per-minute rate limits, timeouts).

Two kinds of failure are NOT retried here:
  - a broken Pydantic contract: waiting does not fix it (AgenticFirm retries it at once,
    then uses the deterministic fallback);
  - an exhausted DAILY / plan quota (429 'per day'): waiting seconds does not fix it, so we stop
    with LLMQuotaExhausted instead of hiding the problem behind the fallback.
"""
import time

TRANSIENT_CODES = {429, 500, 502, 503, 504}
TRANSIENT_TEXT = ("unavailable", "high demand", "rate limit", "resource_exhausted",
                  "overloaded", "timed out", "timeout", "connection")


class LLMQuotaExhausted(RuntimeError):
    """The provider's daily/plan quota is used up. Change model or key, or wait for the reset."""


def is_quota_exhausted(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    compact = text.replace(" ", "")
    return ("quota" in text or "resource_exhausted" in text) and (
        "perday" in compact or "daily" in text or "billing" in text)


def is_transient(exc: BaseException) -> bool:
    if is_quota_exhausted(exc):
        return False
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in TRANSIENT_CODES:
        return True
    text = f"{type(exc).__name__} {exc}".lower()
    return any(t in text for t in TRANSIENT_TEXT)


def retry_transient(fn, attempts: int = 4, wait: float = 5.0, sleep=None, on_retry=None):
    """Call fn(); on a transient error wait wait, 2*wait, 4*wait... and try again."""
    sleep = sleep or time.sleep
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            if is_quota_exhausted(e):
                raise LLMQuotaExhausted(str(e)[:300]) from e
            if not is_transient(e) or i == attempts - 1:
                raise
            delay = wait * 2 ** i
            if on_retry:
                on_retry(i + 1, delay, e)
            sleep(delay)
