"""Walk one request through the Phase 3.5 graph and show every LLM boundary.

The Lucerne → Lugano loop uses fake weather/transport so the constraint failure
is stable.  Destination choice and the final recommendation use OpenAI when
OPENAI_API_KEY is set in backend/.env.  Without a key, a ScriptedPlanner
returns the same PlannerDecision objects the live model is asked to produce.

Run from backend/:
    uv run python scripts/demo_phase_3_5.py
    uv run python scripts/demo_phase_3_5.py --live
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import date, datetime

from app.agent.graph import LangGraphTripAgent
from app.agent.planner import (
    OpenAIPlanner,
    ScriptedPlanner,
    SequentialPlanner,
    build_destination_choice_messages,
    build_recommendation_messages,
    remaining_destinations,
)
from app.models.planner import PlannerDecision, TripRecommendation
from app.models.trip import TransportOption, TripRequest, WeatherResult


class FakeWeatherClient:
    def __init__(self, temperatures: dict[str, float]) -> None:
        self.temperatures = temperatures

    async def get_weather(self, city: str, requested_date: date) -> WeatherResult:
        return WeatherResult(
            location=city,
            date=requested_date,
            max_temperature_c=self.temperatures[city],
            min_temperature_c=10.0,
            precipitation_mm=0.0,
            precipitation_probability=0.0,
            summary="clear sky",
        )


class FakeTransportClient:
    def __init__(self, durations: dict[str, int]) -> None:
        self.durations = durations

    async def search_connections(
        self, origin: str, destination: str, requested_date: date
    ) -> TransportOption:
        return TransportOption(
            origin=origin,
            destination=destination,
            departure=datetime(2026, 8, 29, 9, 0),
            arrival=datetime(2026, 8, 29, 11, 5),
            duration_minutes=self.durations[destination],
            transfers=0,
            products=["IR"] if destination == "Lucerne" else ["IC"],
        )


class PrintingPlanner:
    """Print the exact OpenAI messages, then delegate to the real planner."""

    def __init__(self, inner: SequentialPlanner | ScriptedPlanner | OpenAIPlanner) -> None:
        self.inner = inner
        self.choice_calls = 0

    async def choose_destination(self, request, remaining, destinations_tried, candidates):
        self.choice_calls += 1
        messages = build_destination_choice_messages(
            request, remaining, destinations_tried, candidates
        )
        print(f"\n=== LLM #{self.choice_calls}: choose_destination ===")
        print("node: choose_destination")
        print(
            f"model: {self.inner.model_name}"
            if isinstance(self.inner, OpenAIPlanner)
            else "planner: scripted/sequential"
        )
        print("structured schema: PlannerDecision")
        print("messages sent:")
        print(json.dumps(messages, indent=2))
        decision = await self.inner.choose_destination(
            request, remaining, destinations_tried, candidates
        )
        print("parsed PlannerDecision:")
        print(decision.model_dump_json(indent=2))
        return decision

    async def write_recommendation(self, request, candidate):
        messages = build_recommendation_messages(request, candidate)
        print("\n=== LLM final: recommend ===")
        print("node: recommend")
        print(
            f"model: {self.inner.model_name}"
            if isinstance(self.inner, OpenAIPlanner)
            else "planner: scripted/sequential"
        )
        print("structured schema: TripRecommendation")
        print("messages sent:")
        print(json.dumps(messages, indent=2))
        recommendation = await self.inner.write_recommendation(request, candidate)
        print("parsed TripRecommendation:")
        print(recommendation.model_dump_json(indent=2))
        return recommendation


def example_request() -> TripRequest:
    return TripRequest(
        date=date(2026, 8, 29),
        preferences=["lake", "old town"],
    )


async def main(live: bool) -> None:
    request = example_request()
    print("User request:")
    print(
        "Find me a sunny day trip from Zurich this Saturday, under CHF 150, "
        "max 3 hours each way, at least 20°C, preferably lake + old town."
    )
    print("\nTripRequest (constructed in Python, no LLM):")
    print(request.model_dump_json(indent=2))
    print("\nPlannerDecision schema:")
    print(json.dumps(PlannerDecision.model_json_schema(), indent=2))
    print("\nTripRecommendation schema:")
    print(json.dumps(TripRecommendation.model_json_schema(), indent=2))

    if live:
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is required for --live")
        inner: SequentialPlanner | ScriptedPlanner | OpenAIPlanner = OpenAIPlanner()
        print(f"\nUsing OpenAIPlanner against {inner.model_name}.")
    else:
        inner = ScriptedPlanner(
            ["Lucerne", "Lugano"],
            recommendation=TripRecommendation(
                summary="Lugano is a sunny lake day trip that already passed the hard limits.",
                preference_fit="Lugano has a lake and an old town, matching the stored preferences.",
            ),
        )
        print("\nUsing ScriptedPlanner (Lucerne then Lugano). Pass --live to call OpenAI.")

    agent = LangGraphTripAgent(
        FakeWeatherClient({"Lucerne": 15.0, "Lugano": 24.0}),
        FakeTransportClient({"Lucerne": 62, "Lugano": 125}),
        ("Lucerne", "Lugano"),
        planner=PrintingPlanner(inner),
    )

    print("\n=== graph execution ===")
    result = await agent.plan(request)
    print("\n=== final TripPlanResult ===")
    print(result.model_dump_json(indent=2))
    print(
        "\nUnused remaining cities:",
        remaining_destinations(("Lucerne", "Lugano"), [c.destination for c in result.candidates]),
    )


if __name__ == "__main__":
    asyncio.run(main(live="--live" in sys.argv))
