"""Reusable retry policy for temporary external-service failures.

This module deliberately retries technical failures only.  A city that misses
a temperature limit, malformed provider data, or an invalid planner decision
is not transient and must follow its ordinary error or agent-loop path.
"""

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

MAX_RETRIES = 3
BACKOFF_DELAYS_SECONDS: tuple[float, ...] = (0.5, 1.0, 2.0)
REQUEST_TIMEOUT_SECONDS = 15.0

T = TypeVar("T")
Sleep = Callable[[float], Awaitable[None]]


def is_retryable_error(error: Exception) -> bool:
    """Return whether ``error`` represents a temporary technical failure."""

    if isinstance(error, (asyncio.TimeoutError, httpx.TimeoutException, httpx.NetworkError)):
        return True

    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code == 429 or 500 <= error.response.status_code <= 599

    if isinstance(error, (APITimeoutError, APIConnectionError, RateLimitError)):
        return True

    if isinstance(error, APIStatusError):
        return error.status_code == 429 or 500 <= error.status_code <= 599

    return False


async def retry_async(
    operation: Callable[[], Awaitable[T]],
    *,
    timeout_seconds: float = REQUEST_TIMEOUT_SECONDS,
    sleep: Sleep = asyncio.sleep,
) -> T:
    """Run an async operation with a timeout and 0.5/1/2-second backoff.

    The initial call is followed by at most ``MAX_RETRIES`` more attempts.
    The final exception is deliberately re-raised so callers do not mistake a
    permanently unavailable tool for a valid observation.
    """

    retries_used = 0
    while True:
        try:
            return await asyncio.wait_for(operation(), timeout=timeout_seconds)
        except Exception as error:
            if not is_retryable_error(error) or retries_used == MAX_RETRIES:
                raise

            delay_seconds = BACKOFF_DELAYS_SECONDS[retries_used]
            retries_used += 1
            await sleep(delay_seconds)
