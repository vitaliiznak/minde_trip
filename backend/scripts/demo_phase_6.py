"""Demonstrate Phase 6's safe execution trace and optional Langfuse forwarding.

Run from backend/:
    uv run python scripts/demo_phase_6.py
    uv run python scripts/demo_phase_6.py --live

Copy backend/.env.example to backend/.env and set LANGFUSE_PUBLIC_KEY,
LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL, and LANGFUSE_TRACING_ENVIRONMENT
to mirror this same trace to Langfuse.  ``--live`` also requires OPENAI_API_KEY
and uses OpenAIPlanner
directly, so Langfuse records real LLM generation observations.  The model is
``OPENAI_MODEL`` or ``gpt-5.6-luna``.  Without those credentials, the typed local
trace below is still complete and deterministic apart from tiny measured
latencies.
"""

import asyncio
from collections import Counter
from datetime import date, datetime
import os
import sys

import httpx

from app.agent.graph import LangGraphTripAgent
from app.agent.planner import DestinationPlanner, OpenAIPlanner, ScriptedPlanner
from app.models.trip import TransportOption, TripRequest, WeatherResult
from app.observability import create_trip_observer


class FakeWeatherClient:
    def __init__(self) -> None:
        self._lugano_attempts = 0

    async def get_weather(self, city: str, requested_date: date) -> WeatherResult:
        if city == "Lugano":
            self._lugano_attempts += 1
            if self._lugano_attempts == 1:
                raise httpx.ReadTimeout("simulated temporary weather timeout")

        temperatures = {"Lucerne": 15.0, "Lugano": 25.0, "Montreux": 26.0}
        return WeatherResult(
            location=city,
            date=requested_date,
            max_temperature_c=temperatures[city],
            min_temperature_c=10.0,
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


async def main(live: bool) -> None:
    thread_id = "phase-6-demo"
    observer = create_trip_observer(tags=["demo"])
    if live:
        if not os.getenv("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is required for --live")
        planner: DestinationPlanner = OpenAIPlanner()
    else:
        planner = ScriptedPlanner(["Lucerne", "Lugano", "Montreux"])

    agent = LangGraphTripAgent(
        FakeWeatherClient(),
        FakeTransportClient(),
        ("Lucerne", "Lugano", "Montreux"),
        planner=planner,
        observer=observer,
    )
    request = TripRequest(date=date(2026, 8, 29), preferences=["lake", "old town"])

    first_review = await agent.start(request, thread_id)
    second_review = await agent.resume(thread_id, "find_another")
    completed = await agent.resume(thread_id, "accept")
    trace = observer.get_trace(thread_id)

    print(f"thread: {thread_id}")
    print(f"observer: {type(observer).__name__}")
    print(f"planner: {type(planner).__name__}")
    if isinstance(planner, OpenAIPlanner):
        print(f"model: {planner.model_name}")
    print(f"first pause: {first_review.recommended_candidate.destination}")
    print(f"second pause: {second_review.recommended_candidate.destination}")
    print(f"final: {completed.recommended_candidate.destination} ({completed.status})")
    print("\nimportant trace events:")
    important_events = {
        "destination_selected",
        "retry",
        "constraint_passed",
        "constraint_failed",
        "candidate_accepted",
        "candidate_rejected",
        "interrupt",
        "human_response",
        "completed",
    }
    for event in trace.events:
        if event.event_type in important_events:
            location = f" [{event.destination}]" if event.destination else ""
            print(f"{event.sequence:02d} {event.event_type}: {event.name}{location}")

    print("\nevent counts:")
    for event_type, count in sorted(Counter(event.event_type for event in trace.events).items()):
        print(f"{event_type}: {count}")
    print("\nNo Langfuse credentials are needed for the local trace.")


if __name__ == "__main__":
    asyncio.run(main(live="--live" in sys.argv))
