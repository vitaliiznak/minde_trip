"""The Phase 3 LangGraph representation of the Phase 2 trip-planning loop.

The nodes use the same real API adapters and deterministic constraint helpers
as ``SimpleTripAgent``.  LangGraph makes the state and transitions explicit;
it does not change the planning policy or introduce an LLM.
"""

import asyncio
from collections.abc import Sequence
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agent.simple import DESTINATIONS, estimate_transport_cost, evaluate_constraints
from app.models.trip import (
    CandidateTrip,
    TransportOption,
    TripPlanResult,
    TripRequest,
    WeatherResult,
)
from app.tools.transport import SwissTransportClient
from app.tools.weather import OpenMeteoWeatherClient


class TripState(TypedDict):
    """All data that moves between nodes in the Phase 3 graph."""

    request: TripRequest
    available_destinations: list[str]
    destinations_tried: list[str]
    current_destination: str | None
    weather: WeatherResult | None
    transport: TransportOption | None
    current_candidate: CandidateTrip | None
    candidates: list[CandidateTrip]
    recommended_candidate: CandidateTrip | None
    status: Literal["planning", "recommended", "no_match"]


def build_trip_graph(
    weather_client: OpenMeteoWeatherClient,
    transport_client: SwissTransportClient,
    destinations: Sequence[str] = DESTINATIONS,
):
    """Compile a graph with the same behaviour as the Phase 2 Python loop."""

    controlled_destinations = list(destinations)

    def initialize(state: TripState) -> dict:
        """Prepare the state that the former local variables held."""

        return {
            "available_destinations": controlled_destinations,
            "destinations_tried": [],
            "current_destination": None,
            "weather": None,
            "transport": None,
            "current_candidate": None,
            "candidates": [],
            "recommended_candidate": None,
            "status": "planning",
        }

    def choose_destination(state: TripState) -> dict:
        """Select the next untried controlled destination."""

        destination = next(
            city
            for city in state["available_destinations"]
            if city not in state["destinations_tried"]
        )
        return {
            "current_destination": destination,
            "destinations_tried": [*state["destinations_tried"], destination],
        }

    async def gather_data(state: TripState) -> dict:
        """Fetch the independent weather and transport observations concurrently."""

        destination = state["current_destination"]
        if destination is None:
            raise ValueError("gather_data requires a selected destination")

        weather, transport = await asyncio.gather(
            weather_client.get_weather(destination, state["request"].date),
            transport_client.search_connections(
                origin=state["request"].origin,
                destination=destination,
                requested_date=state["request"].date,
            ),
        )
        return {"weather": weather, "transport": transport}

    def check_constraints(state: TripState) -> dict:
        """Build a candidate and apply hard constraints with normal Python."""

        destination = state["current_destination"]
        weather = state["weather"]
        transport = state["transport"]
        if destination is None or weather is None or transport is None:
            raise ValueError("check_constraints requires destination, weather, and transport")

        provisional_candidate = CandidateTrip(
            destination=destination,
            weather=weather,
            transport=transport,
            estimated_transport_cost_chf=estimate_transport_cost(transport.duration_minutes),
            constraint_results={},
            accepted=False,
        )
        constraint_results = evaluate_constraints(state["request"], provisional_candidate)
        candidate = provisional_candidate.model_copy(
            update={
                "constraint_results": constraint_results,
                "accepted": all(constraint_results.values()),
            }
        )
        return {
            "current_candidate": candidate,
            "candidates": [*state["candidates"], candidate],
        }

    def route_after_constraints(
        state: TripState,
    ) -> Literal["recommend", "choose_destination", "no_match"]:
        """Express the old ``if accepted / continue / return`` control flow."""

        candidate = state["current_candidate"]
        if candidate is None:
            raise ValueError("routing requires a checked candidate")
        if candidate.accepted:
            return "recommend"
        if any(
            city not in state["destinations_tried"]
            for city in state["available_destinations"]
        ):
            return "choose_destination"
        return "no_match"

    def recommend(state: TripState) -> dict:
        """Finish with the accepted candidate."""

        return {
            "status": "recommended",
            "recommended_candidate": state["current_candidate"],
        }

    def no_match(_: TripState) -> dict:
        """Finish after every controlled destination has been rejected."""

        return {"status": "no_match", "recommended_candidate": None}

    builder = StateGraph(TripState)
    builder.add_node("initialize", initialize)
    builder.add_node("choose_destination", choose_destination)
    builder.add_node("gather_data", gather_data)
    builder.add_node("check_constraints", check_constraints)
    builder.add_node("recommend", recommend)
    builder.add_node("no_match", no_match)

    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "choose_destination")
    builder.add_edge("choose_destination", "gather_data")
    builder.add_edge("gather_data", "check_constraints")
    builder.add_conditional_edges("check_constraints", route_after_constraints)
    builder.add_edge("recommend", END)
    builder.add_edge("no_match", END)

    return builder.compile()


class LangGraphTripAgent:
    """Small façade that preserves the Phase 2 ``plan`` interface for callers."""

    def __init__(
        self,
        weather_client: OpenMeteoWeatherClient,
        transport_client: SwissTransportClient,
        destinations: Sequence[str] = DESTINATIONS,
    ) -> None:
        self._destinations = tuple(destinations)
        self.graph = build_trip_graph(
            weather_client,
            transport_client,
            self._destinations,
        )
        # Eight rejected cities need 26 node executions plus one terminal
        # scheduling step.  LangGraph's default recursion allowance is 25, so
        # permit this known finite Phase 3 path.
        # Phase 4 will introduce the product-level MAX_GRAPH_STEPS safeguard.
        self._recursion_limit = 3 + (3 * len(self._destinations))

    async def plan(self, request: TripRequest) -> TripPlanResult:
        """Run the graph and translate its final state into the public result model."""

        final_state = await self.graph.ainvoke(
            {"request": request},
            {"recursion_limit": self._recursion_limit},
        )
        return TripPlanResult(
            status=final_state["status"],
            candidates=final_state["candidates"],
            recommended_candidate=final_state["recommended_candidate"],
        )
