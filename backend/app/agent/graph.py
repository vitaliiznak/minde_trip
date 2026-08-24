"""The Phase 3 LangGraph loop, with a replaceable destination-selection policy.

Phase 3 used a fixed city order.  Phase 3.5 keeps that loop and lets a planner
choose the next remaining city.  ``SequentialPlanner`` preserves the old order.
``OpenAIPlanner`` makes that choice with a structured OpenAI call.  Weather,
transport, and hard-constraint checks stay ordinary Python.
"""

import asyncio
from collections.abc import Sequence
from typing import Literal, TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.agent.planner import DestinationPlanner, SequentialPlanner, remaining_destinations
from app.agent.simple import DESTINATIONS, estimate_transport_cost, evaluate_constraints
from app.models.planner import PlannerDecision, TripRecommendation
from app.models.trip import (
    CandidateTrip,
    TransportOption,
    TripPlanResult,
    TripRequest,
    WeatherResult,
)
from app.retry import REQUEST_TIMEOUT_SECONDS, retry_async
from app.tools.transport import SwissTransportClient
from app.tools.weather import OpenMeteoWeatherClient

MAX_DESTINATIONS = 5
MAX_GRAPH_STEPS = 20
HumanResponse = Literal["accept", "find_another"]


class TripState(TypedDict):
    """All data that moves between nodes in the trip graph."""

    request: TripRequest
    thread_id: str
    available_destinations: list[str]
    destinations_tried: list[str]
    current_destination: str | None
    weather: WeatherResult | None
    transport: TransportOption | None
    current_candidate: CandidateTrip | None
    candidates: list[CandidateTrip]
    recommended_candidate: CandidateTrip | None
    planner_decision: PlannerDecision | None
    recommendation: TripRecommendation | None
    human_response: HumanResponse | None
    status: Literal["planning", "awaiting_approval", "completed", "no_match"]
    graph_steps: int


def build_trip_graph(
    weather_client: OpenMeteoWeatherClient,
    transport_client: SwissTransportClient,
    destinations: Sequence[str] = DESTINATIONS,
    planner: DestinationPlanner | None = None,
    checkpointer: InMemorySaver | None = None,
):
    """Compile the Phase 3 loop with an injectable destination planner."""

    controlled_destinations = list(destinations)
    destination_planner = planner or SequentialPlanner()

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
            "planner_decision": None,
            "recommendation": None,
            "human_response": None,
            "status": "planning",
            "graph_steps": 1,
        }

    async def choose_destination(state: TripState) -> dict:
        """Ask the planner which remaining city to investigate next."""

        remaining = remaining_destinations(
            state["available_destinations"],
            state["destinations_tried"],
        )
        if not remaining:
            raise ValueError("choose_destination requires a remaining destination")

        decision = await destination_planner.choose_destination(
            request=state["request"],
            remaining=remaining,
            destinations_tried=state["destinations_tried"],
            candidates=state["candidates"],
        )
        if decision.action != "investigate" or decision.destination not in remaining:
            raise ValueError(
                "Planner must investigate one remaining destination, "
                f"got action={decision.action!r} destination={decision.destination!r} "
                f"remaining={remaining}"
            )

        return {
            "current_destination": decision.destination,
            "destinations_tried": [*state["destinations_tried"], decision.destination],
            "planner_decision": decision,
            "graph_steps": state["graph_steps"] + 1,
        }

    async def gather_data(state: TripState) -> dict:
        """Fetch the independent weather and transport observations concurrently."""

        destination = state["current_destination"]
        if destination is None:
            raise ValueError("gather_data requires a selected destination")

        weather, transport = await asyncio.gather(
            retry_async(
                lambda: weather_client.get_weather(destination, state["request"].date),
                timeout_seconds=REQUEST_TIMEOUT_SECONDS,
            ),
            retry_async(
                lambda: transport_client.search_connections(
                    origin=state["request"].origin,
                    destination=destination,
                    requested_date=state["request"].date,
                ),
                timeout_seconds=REQUEST_TIMEOUT_SECONDS,
            ),
        )
        return {
            "weather": weather,
            "transport": transport,
            "graph_steps": state["graph_steps"] + 1,
        }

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
            "graph_steps": state["graph_steps"] + 1,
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
        if can_investigate_another_destination(state):
            return "choose_destination"
        return "no_match"

    async def recommend(state: TripState) -> dict:
        """Write user-facing prose for a candidate Python has already accepted."""

        candidate = state["current_candidate"]
        if candidate is None:
            raise ValueError("recommend requires an accepted candidate")

        recommendation = await destination_planner.write_recommendation(
            state["request"],
            candidate,
        )
        return {
            "status": "awaiting_approval",
            "recommended_candidate": candidate,
            "recommendation": recommendation,
            "graph_steps": state["graph_steps"] + 1,
        }

    def human_review(state: TripState) -> dict:
        """Pause after a recommendation until the user accepts or rejects it.

        ``interrupt`` resumes by re-running this node from its beginning, so
        all code before it is intentionally pure payload construction.
        """

        candidate = state["recommended_candidate"]
        recommendation = state["recommendation"]
        if candidate is None or recommendation is None:
            raise ValueError("human_review requires a recommendation")

        response = interrupt(
            {
                "type": "human_review",
                "thread_id": state["thread_id"],
                "candidate": candidate.model_dump(mode="json"),
                "recommendation": recommendation.model_dump(mode="json"),
                "allowed_responses": ["accept", "find_another"],
            }
        )
        if response not in {"accept", "find_another"}:
            raise ValueError("human response must be 'accept' or 'find_another'")

        updated_candidate = candidate.model_copy(
            update={"user_approved": response == "accept"}
        )
        return {
            "current_candidate": updated_candidate,
            "candidates": replace_candidate(state["candidates"], updated_candidate),
            "recommended_candidate": updated_candidate if response == "accept" else None,
            "recommendation": recommendation if response == "accept" else None,
            "human_response": response,
            "status": "planning" if response == "find_another" else "awaiting_approval",
            "graph_steps": state["graph_steps"] + 1,
        }

    def route_after_human_review(
        state: TripState,
    ) -> Literal["complete", "choose_destination", "no_match"]:
        """Accept ends the run; rejection returns to the planning loop."""

        if state["human_response"] == "accept":
            return "complete"
        if state["human_response"] == "find_another":
            if can_investigate_another_destination(state):
                return "choose_destination"
            return "no_match"
        raise ValueError("human_review must set a response before routing")

    def complete(state: TripState) -> dict:
        """Mark the approved recommendation as the durable final outcome."""

        return {"status": "completed", "graph_steps": state["graph_steps"] + 1}

    def no_match(state: TripState) -> dict:
        """Finish after every controlled destination has been rejected."""

        return {
            "status": "no_match",
            "recommended_candidate": None,
            "recommendation": None,
            "graph_steps": state["graph_steps"] + 1,
        }

    builder = StateGraph(TripState)
    builder.add_node("initialize", initialize)
    builder.add_node("choose_destination", choose_destination)
    builder.add_node("gather_data", gather_data)
    builder.add_node("check_constraints", check_constraints)
    builder.add_node("recommend", recommend)
    builder.add_node("human_review", human_review)
    builder.add_node("complete", complete)
    builder.add_node("no_match", no_match)

    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "choose_destination")
    builder.add_edge("choose_destination", "gather_data")
    builder.add_edge("gather_data", "check_constraints")
    builder.add_conditional_edges("check_constraints", route_after_constraints)
    builder.add_edge("recommend", "human_review")
    builder.add_conditional_edges("human_review", route_after_human_review)
    builder.add_edge("complete", END)
    builder.add_edge("no_match", END)

    return builder.compile(checkpointer=checkpointer or create_checkpointer())


class LangGraphTripAgent:
    """Small façade that preserves the Phase 2 ``plan`` interface for callers."""

    def __init__(
        self,
        weather_client: OpenMeteoWeatherClient,
        transport_client: SwissTransportClient,
        destinations: Sequence[str] = DESTINATIONS,
        planner: DestinationPlanner | None = None,
        checkpointer: InMemorySaver | None = None,
    ) -> None:
        self._destinations = tuple(destinations)
        self._planner = planner or SequentialPlanner()
        self.checkpointer = checkpointer or create_checkpointer()
        self.graph = build_trip_graph(
            weather_client,
            transport_client,
            self._destinations,
            self._planner,
            self.checkpointer,
        )
        self._recursion_limit = MAX_GRAPH_STEPS

    async def start(self, request: TripRequest, thread_id: str) -> TripPlanResult:
        """Start a checkpointed planning run that can pause for human review."""

        if not thread_id.strip():
            raise ValueError("thread_id must not be blank")

        final_state = await self.graph.ainvoke(
            {"request": request, "thread_id": thread_id},
            self._config(thread_id),
        )
        return self._result_from_state(final_state)

    async def resume(self, thread_id: str, response: HumanResponse) -> TripPlanResult:
        """Resume one paused thread with an explicit human approval decision."""

        if response not in {"accept", "find_another"}:
            raise ValueError("response must be 'accept' or 'find_another'")

        final_state = await self.graph.ainvoke(
            Command(resume=response),
            self._config(thread_id),
        )
        return self._result_from_state(final_state)

    async def plan(self, request: TripRequest) -> TripPlanResult:
        """Start a run with a generated thread ID for backwards-compatible demos."""

        return await self.start(request, thread_id=f"trip-{uuid4()}")

    def _config(self, thread_id: str) -> dict:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": self._recursion_limit,
        }

    @staticmethod
    def _result_from_state(final_state: TripState) -> TripPlanResult:
        """Translate persisted graph state into the public result model."""

        return TripPlanResult(
            status=final_state["status"],
            candidates=final_state["candidates"],
            recommended_candidate=final_state["recommended_candidate"],
            recommendation=final_state["recommendation"],
            thread_id=final_state["thread_id"],
        )


def can_investigate_another_destination(state: TripState) -> bool:
    """Apply the Phase 4 city limit before routing around the graph loop."""

    return (
        len(state["destinations_tried"]) < MAX_DESTINATIONS
        and bool(
            remaining_destinations(
                state["available_destinations"],
                state["destinations_tried"],
            )
        )
    )


def replace_candidate(
    candidates: Sequence[CandidateTrip],
    updated_candidate: CandidateTrip,
) -> list[CandidateTrip]:
    """Preserve history while attaching the human decision to one candidate."""

    return [
        updated_candidate if candidate.destination == updated_candidate.destination else candidate
        for candidate in candidates
    ]


def create_checkpointer() -> InMemorySaver:
    """Create an in-memory saver with an explicit safe state-model allowlist."""

    return InMemorySaver(
        serde=JsonPlusSerializer(
            allowed_msgpack_modules=(
                TripRequest,
                WeatherResult,
                TransportOption,
                CandidateTrip,
                PlannerDecision,
                TripRecommendation,
            )
        )
    )
