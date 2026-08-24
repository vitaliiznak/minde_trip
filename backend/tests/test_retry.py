import asyncio

import httpx
import pytest

from app.retry import BACKOFF_DELAYS_SECONDS, MAX_RETRIES, is_retryable_error, retry_async


@pytest.mark.asyncio
async def test_retry_recovers_from_two_timeouts_with_exponential_backoff() -> None:
    calls = 0
    observed_delays: list[float] = []

    async def operation() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise httpx.ReadTimeout("simulated temporary timeout")
        return "weather loaded"

    async def record_sleep(delay_seconds: float) -> None:
        observed_delays.append(delay_seconds)

    result = await retry_async(operation, sleep=record_sleep)

    assert result == "weather loaded"
    assert calls == 3
    assert observed_delays == [0.5, 1.0]


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [(429, True), (500, True), (599, True), (400, False), (404, False)],
)
def test_only_transient_http_statuses_are_retryable(status_code: int, expected: bool) -> None:
    request = httpx.Request("GET", "https://example.test")
    response = httpx.Response(status_code, request=request)
    error = httpx.HTTPStatusError("status error", request=request, response=response)

    assert is_retryable_error(error) is expected


@pytest.mark.asyncio
async def test_retry_stops_after_three_retries() -> None:
    calls = 0
    observed_delays: list[float] = []

    async def operation() -> None:
        nonlocal calls
        calls += 1
        raise asyncio.TimeoutError("simulated timeout")

    async def record_sleep(delay_seconds: float) -> None:
        observed_delays.append(delay_seconds)

    with pytest.raises(asyncio.TimeoutError):
        await retry_async(operation, sleep=record_sleep)

    assert calls == MAX_RETRIES + 1
    assert observed_delays == list(BACKOFF_DELAYS_SECONDS)


@pytest.mark.asyncio
async def test_retry_does_not_retry_a_non_technical_error() -> None:
    calls = 0

    async def operation() -> None:
        nonlocal calls
        calls += 1
        raise ValueError("unknown city is not a temporary failure")

    with pytest.raises(ValueError, match="unknown city"):
        await retry_async(operation)

    assert calls == 1
