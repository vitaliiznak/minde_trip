"""Run the Phase 3 LangGraph trip planner against the real APIs.

Run from backend/:
    uv run python scripts/demo_phase_3.py 2026-08-29
"""

import asyncio
import sys
from datetime import date

import httpx

from app.agent.graph import LangGraphTripAgent
from app.models.trip import TripRequest
from app.tools.transport import SwissTransportClient
from app.tools.weather import OpenMeteoWeatherClient


async def main(requested_date: date) -> None:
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

    print("TripPlanResult from LangGraph:")
    print(result.model_dump_json(indent=2))
    print("\nNote: estimated_transport_cost_chf is a synthetic one-way estimate, not a fare.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/demo_phase_3.py YYYY-MM-DD")

    asyncio.run(main(date.fromisoformat(sys.argv[1])))
