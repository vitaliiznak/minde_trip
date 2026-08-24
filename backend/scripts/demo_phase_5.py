"""Demonstrate a checkpointed LangGraph interrupt and resume flow.

Run from backend/:
    uv run python scripts/demo_phase_5.py
"""

import asyncio
from datetime import date, datetime

from app.agent.graph import LangGraphTripAgent
from app.agent.planner import ScriptedPlanner
from app.models.trip import TransportOption, TripRequest, WeatherResult


class FakeWeatherClient:
    async def get_weather(self, city: str, requested_date: date) -> WeatherResult:
        return WeatherResult(
            location=city,
            date=requested_date,
            max_temperature_c=24.0 if city == "Lucerne" else 25.0,
            min_temperature_c=12.0,
            precipitation_mm=0.0,
            precipitation_probability=0.0,
            summary="clear sky",
        )


class FakeTransportClient:
    async def search_connections(
        self, origin: str, destination: str, requested_date: date
    ) -> TransportOption:
        return TransportOption(
            origin=origin,
            destination=destination,
            departure=datetime(2026, 8, 29, 9, 0),
            arrival=datetime(2026, 8, 29, 10, 0),
            duration_minutes=60,
            transfers=0,
            products=["IC"],
        )


async def main() -> None:
    thread_id = "phase-5-demo"
    agent = LangGraphTripAgent(
        FakeWeatherClient(),
        FakeTransportClient(),
        ("Lucerne", "Lugano"),
        planner=ScriptedPlanner(["Lucerne", "Lugano"]),
    )
    request = TripRequest(date=date(2026, 8, 29), preferences=["lake", "old town"])

    first_review = await agent.start(request, thread_id)
    print(f"paused thread: {first_review.thread_id}")
    print(f"first candidate: {first_review.recommended_candidate.destination}")
    print(f"status: {first_review.status}")

    second_review = await agent.resume(thread_id, "find_another")
    print("\nresumed with: find_another")
    print(f"tried: {[candidate.destination for candidate in second_review.candidates]}")
    print(f"second candidate: {second_review.recommended_candidate.destination}")
    print(f"status: {second_review.status}")

    completed = await agent.resume(thread_id, "accept")
    print("\nresumed with: accept")
    print(f"approved destination: {completed.recommended_candidate.destination}")
    print(f"status: {completed.status}")


if __name__ == "__main__":
    asyncio.run(main())
