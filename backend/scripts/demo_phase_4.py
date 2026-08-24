"""Demonstrate Phase 4 retry policy, then plan a trip against the live APIs.

The retry block is simulated so a timeout is guaranteed.  The trip graph uses
Open-Meteo and Swiss Transport, with the same retry wrapper around each call.

Run from backend/:
    uv run python scripts/demo_phase_4.py 2026-08-29
"""

import asyncio
import sys
from datetime import date

import httpx

from app.agent.graph import MAX_DESTINATIONS, MAX_GRAPH_STEPS, LangGraphTripAgent
from app.models.trip import TripRequest
from app.retry import retry_async
from app.tools.transport import SwissTransportClient
from app.tools.weather import OpenMeteoWeatherClient


async def show_retry_policy() -> None:
    """Show one recoverable timeout without depending on a live API failure."""

    attempts = 0

    async def flaky_weather_request() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("simulated timeout")
        return "weather loaded after retry"

    async def show_backoff(delay_seconds: float) -> None:
        print(f"retrying after {delay_seconds:.1f}s (simulated; no real wait)")

    print("Retry demo:")
    print(await retry_async(flaky_weather_request, sleep=show_backoff))
    print(f"attempts: {attempts}")


async def main(requested_date: date) -> None:
    await show_retry_policy()

    request = TripRequest(
        date=requested_date,
        preferences=["lake", "old town"],
    )
    timeout = httpx.Timeout(15.0)

    async with httpx.AsyncClient(timeout=timeout) as client:
        agent = LangGraphTripAgent(
            weather_client=OpenMeteoWeatherClient(client),
            transport_client=SwissTransportClient(client),
        )
        result = await agent.plan(request)

    print("\nLive API plan:")
    print(f"MAX_DESTINATIONS: {MAX_DESTINATIONS}")
    print(f"MAX_GRAPH_STEPS: {MAX_GRAPH_STEPS}")
    print(f"candidates checked: {[candidate.destination for candidate in result.candidates]}")
    print(f"final status: {result.status}")
    print(result.model_dump_json(indent=2))
    print("\nNote: estimated_transport_cost_chf is a synthetic one-way estimate, not a fare.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/demo_phase_4.py YYYY-MM-DD")

    asyncio.run(main(date.fromisoformat(sys.argv[1])))
