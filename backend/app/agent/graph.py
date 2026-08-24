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

from app.agent.planner import (
    DestinationPlanner,
    SequentialPlanner,
    build_destination_choice_messages,
    build_recommendation_messages,
    remaining_destinations,
)
from app.agent.simple import DESTINATIONS, estimate_transport_cost, evaluate_constraints
from app.models.planner import PlannerDecision, TripRecommendation
from app.models.trip import (
    CandidateTrip,
    TransportOption,
    TripPlanResult,
    TripRequest,
    WeatherResult,
)
from app.observability import TripObserver, create_trip_observer
from app.retry import REQUEST_TIMEOUT_SECONDS, RetryAttempt, retry_async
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
    observer: TripObserver | None = None,
):
    """Compile the Phase 3 loop with an injectable destination planner."""

    controlled_destinations = list(destinations)
    destination_planner = planner or SequentialPlanner()
    trip_observer = observer or create_trip_observer()

    def initialize(state: TripState) -> dict:
        """Prepare the state that the former local variables held."""

        with trip_observer.operation(
            thread_id=state["thread_id"],
            name="initialize",
            observation_type="node",
            input_data={"controlled_destinations": controlled_destinations},
        ) as operation:
            update = {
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
            operation.set_output({"status": "planning", "graph_steps": 1})
            return update

    async def choose_destination(state: TripState) -> dict:
        """Ask the planner which remaining city to investigate next."""

        remaining = remaining_destinations(
            state["available_destinations"],
            state["destinations_tried"],
        )
        if not remaining:
            raise ValueError("choose_destination requires a remaining destination")

        with trip_observer.operation(
            thread_id=state["thread_id"],
            name="choose_destination",
            observation_type="node",
            input_data={"remaining_destinations": remaining},
        ) as operation:
            model_name = getattr(destination_planner, "model_name", None)
            if model_name is None:
                decision = await destination_planner.choose_destination(
                    request=state["request"],
                    remaining=remaining,
                    destinations_tried=state["destinations_tried"],
                    candidates=state["candidates"],
                )
            else:
                with trip_observer.operation(
                    thread_id=state["thread_id"],
                    name="choose_destination",
                    observation_type="generation",
                    input_data={
                        "messages": build_destination_choice_messages(
                            state["request"],
                            remaining,
                            state["destinations_tried"],
                            state["candidates"],
                        ),
                    },
                    model=model_name,
                ) as generation:
                    decision = await destination_planner.choose_destination(
                        request=state["request"],
                        remaining=remaining,
                        destinations_tried=state["destinations_tried"],
                        candidates=state["candidates"],
                    )
                    generation.set_output({"decision": decision.model_dump(mode="json")})
                    usage_details = getattr(destination_planner, "last_usage_details", None)
                    if usage_details is not None:
                        generation.set_usage_details(usage_details)
                        generation.add_metadata(
                            cost_estimation="Langfuse estimates cost from model and usage."
                        )

            if decision.action != "investigate" or decision.destination not in remaining:
                raise ValueError(
                    "Planner must investigate one remaining destination, "
                    f"got action={decision.action!r} destination={decision.destination!r} "
                    f"remaining={remaining}"
                )

            trip_observer.record(
                thread_id=state["thread_id"],
                event_type="destination_selected",
                name="choose_destination",
                destination=decision.destination,
                data={"reason": decision.reason, "confidence": decision.confidence},
            )
            update = {
                "current_destination": decision.destination,
                "destinations_tried": [*state["destinations_tried"], decision.destination],
                "planner_decision": decision,
                "graph_steps": state["graph_steps"] + 1,
            }
            operation.set_output(
                {"destination": decision.destination, "graph_steps": update["graph_steps"]}
            )
            return update

    async def gather_data(state: TripState) -> dict:
        """Fetch the independent weather and transport observations concurrently."""

        destination = state["current_destination"]
        if destination is None:
            raise ValueError("gather_data requires a selected destination")

        async def record_retry(tool_name: str, attempt: RetryAttempt) -> None:
            trip_observer.record(
                thread_id=state["thread_id"],
                event_type="retry",
                name=tool_name,
                destination=destination,
                data={
                    "retry_number": attempt.retry_number,
                    "delay_seconds": attempt.delay_seconds,
                    "error": {"error_type": type(attempt.error).__name__},
                },
            )

        async def load_weather() -> WeatherResult:
            with trip_observer.operation(
                thread_id=state["thread_id"],
                name="weather_api",
                observation_type="tool",
                destination=destination,
                input_data={"city": destination, "date": state["request"].date},
            ) as operation:
                weather = await retry_async(
                    lambda: weather_client.get_weather(destination, state["request"].date),
                    timeout_seconds=REQUEST_TIMEOUT_SECONDS,
                    on_retry=lambda attempt: record_retry("weather_api", attempt),
                )
                operation.set_output(
                    {"status": "success", "result": weather.model_dump(mode="json")}
                )
                return weather

        async def load_transport() -> TransportOption:
            with trip_observer.operation(
                thread_id=state["thread_id"],
                name="transport_api",
                observation_type="tool",
                destination=destination,
                input_data={
                    "origin": state["request"].origin,
                    "destination": destination,
                    "date": state["request"].date,
                },
            ) as operation:
                transport = await retry_async(
                    lambda: transport_client.search_connections(
                        origin=state["request"].origin,
                        destination=destination,
                        requested_date=state["request"].date,
                    ),
                    timeout_seconds=REQUEST_TIMEOUT_SECONDS,
                    on_retry=lambda attempt: record_retry("transport_api", attempt),
                )
                operation.set_output(
                    {"status": "success", "result": transport.model_dump(mode="json")}
                )
                return transport

        with trip_observer.operation(
            thread_id=state["thread_id"],
            name="gather_data",
            observation_type="node",
            destination=destination,
            input_data={"destination": destination},
        ) as operation:
            weather, transport = await asyncio.gather(load_weather(), load_transport())
            update = {
                "weather": weather,
                "transport": transport,
                "graph_steps": state["graph_steps"] + 1,
            }
            operation.set_output({"destination": destination, "graph_steps": update["graph_steps"]})
            return update

    def check_constraints(state: TripState) -> dict:
        """Build a candidate and apply hard constraints with normal Python."""

        destination = state["current_destination"]
        weather = state["weather"]
        transport = state["transport"]
        if destination is None or weather is None or transport is None:
            raise ValueError("check_constraints requires destination, weather, and transport")

        with trip_observer.operation(
            thread_id=state["thread_id"],
            name="check_constraints",
            observation_type="node",
            destination=destination,
        ) as operation:
            provisional_candidate = CandidateTrip(
                destination=destination,
                weather=weather,
                transport=transport,
                estimated_transport_cost_chf=estimate_transport_cost(transport.duration_minutes),
                constraint_results={},
                accepted=False,
            )
            constraint_results = evaluate_constraints(state["request"], provisional_candidate)
            for constraint_name, passed in constraint_results.items():
                trip_observer.record(
                    thread_id=state["thread_id"],
                    event_type="constraint_passed" if passed else "constraint_failed",
                    name=constraint_name,
                    destination=destination,
                    data={"passed": passed},
                )
            candidate = provisional_candidate.model_copy(
                update={
                    "constraint_results": constraint_results,
                    "accepted": all(constraint_results.values()),
                }
            )
            trip_observer.record(
                thread_id=state["thread_id"],
                event_type="candidate_accepted" if candidate.accepted else "candidate_rejected",
                name="candidate_evaluated",
                destination=destination,
                data={"constraint_results": constraint_results},
            )
            update = {
                "current_candidate": candidate,
                "candidates": [*state["candidates"], candidate],
                "graph_steps": state["graph_steps"] + 1,
            }
            operation.set_output(
                {
                    "accepted": candidate.accepted,
                    "constraint_results": constraint_results,
                    "graph_steps": update["graph_steps"],
                }
            )
            return update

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

        with trip_observer.operation(
            thread_id=state["thread_id"],
            name="recommend",
            observation_type="node",
            destination=candidate.destination,
        ) as operation:
            model_name = getattr(destination_planner, "model_name", None)
            if model_name is None:
                recommendation = await destination_planner.write_recommendation(
                    state["request"],
                    candidate,
                )
            else:
                with trip_observer.operation(
                    thread_id=state["thread_id"],
                    name="write_recommendation",
                    observation_type="generation",
                    destination=candidate.destination,
                    input_data={
                        "messages": build_recommendation_messages(state["request"], candidate),
                    },
                    model=model_name,
                ) as generation:
                    recommendation = await destination_planner.write_recommendation(
                        state["request"],
                        candidate,
                    )
                    generation.set_output(recommendation.model_dump(mode="json"))
                    usage_details = getattr(destination_planner, "last_usage_details", None)
                    if usage_details is not None:
                        generation.set_usage_details(usage_details)
                        generation.add_metadata(
                            cost_estimation="Langfuse estimates cost from model and usage."
                        )

            update = {
                "status": "awaiting_approval",
                "recommended_candidate": candidate,
                "recommendation": recommendation,
                "graph_steps": state["graph_steps"] + 1,
            }
            operation.set_output(
                {
                    "destination": candidate.destination,
                    "graph_steps": update["graph_steps"],
                    "status": "awaiting_approval",
                }
            )
            return update

    def human_review(state: TripState) -> dict:
        """Pause after a recommendation until the user accepts or rejects it.

        ``interrupt`` resumes by re-running this node from its beginning, so
        all code before it is intentionally pure payload construction.
        """

        candidate = state["recommended_candidate"]
        recommendation = state["recommendation"]
        if candidate is None or recommendation is None:
            raise ValueError("human_review requires a recommendation")

        with trip_observer.operation(
            thread_id=state["thread_id"],
            name="human_review",
            observation_type="node",
            destination=candidate.destination,
            input_data={"allowed_responses": ["accept", "find_another"]},
        ) as operation:
            # ``interrupt`` restarts this node on resume.  The outer agent
            # records the actual pause after LangGraph returns an interrupted
            # result, avoiding a false second "interrupt" event on resume.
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

            trip_observer.record(
                thread_id=state["thread_id"],
                event_type="human_response",
                name="human_review",
                destination=candidate.destination,
                data={"response": response},
            )
            updated_candidate = candidate.model_copy(
                update={"user_approved": response == "accept"}
            )
            update = {
                "current_candidate": updated_candidate,
                "candidates": replace_candidate(state["candidates"], updated_candidate),
                "recommended_candidate": updated_candidate if response == "accept" else None,
                "recommendation": recommendation if response == "accept" else None,
                "human_response": response,
                "status": "planning" if response == "find_another" else "awaiting_approval",
                "graph_steps": state["graph_steps"] + 1,
            }
            operation.set_output(
                {
                    "response": response,
                    "status": update["status"],
                    "graph_steps": update["graph_steps"],
                }
            )
            return update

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

        with trip_observer.operation(
            thread_id=state["thread_id"],
            name="complete",
            observation_type="node",
            destination=state["current_destination"],
        ) as operation:
            update = {"status": "completed", "graph_steps": state["graph_steps"] + 1}
            trip_observer.record(
                thread_id=state["thread_id"],
                event_type="completed",
                name="trip_search",
                destination=state["current_destination"],
                data={"status": "completed", "graph_steps": update["graph_steps"]},
            )
            operation.set_output(update)
            return update

    def no_match(state: TripState) -> dict:
        """Finish after every controlled destination has been rejected."""

        with trip_observer.operation(
            thread_id=state["thread_id"],
            name="no_match",
            observation_type="node",
        ) as operation:
            update = {
                "status": "no_match",
                "recommended_candidate": None,
                "recommendation": None,
                "graph_steps": state["graph_steps"] + 1,
            }
            trip_observer.record(
                thread_id=state["thread_id"],
                event_type="completed",
                name="trip_search",
                data={
                    "status": "no_match",
                    "graph_steps": update["graph_steps"],
                    "destinations_tried": state["destinations_tried"],
                },
            )
            operation.set_output(update)
            return update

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
        observer: TripObserver | None = None,
    ) -> None:
        self._destinations = tuple(destinations)
        self._planner = planner or SequentialPlanner()
        self.checkpointer = checkpointer or create_checkpointer()
        self.observer = observer or create_trip_observer()
        self.graph = build_trip_graph(
            weather_client,
            transport_client,
            self._destinations,
            self._planner,
            self.checkpointer,
            self.observer,
        )
        self._recursion_limit = MAX_GRAPH_STEPS

    async def start(self, request: TripRequest, thread_id: str) -> TripPlanResult:
        """Start a checkpointed planning run that can pause for human review."""

        if not thread_id.strip():
            raise ValueError("thread_id must not be blank")

        try:
            with self.observer.operation(
                thread_id=thread_id,
                name="trip-search",
                observation_type="agent",
                input_data={"request": request.model_dump(mode="json")},
            ) as operation:
                final_state = await self.graph.ainvoke(
                    {"request": request, "thread_id": thread_id},
                    self._config(thread_id),
                )
                result = self._result_from_state(final_state)
                self._record_pause_if_needed(result)
                operation.set_output(self._result_summary(result))
                return result
        finally:
            self.observer.flush()

    async def resume(self, thread_id: str, response: HumanResponse) -> TripPlanResult:
        """Resume one paused thread with an explicit human approval decision."""

        if response not in {"accept", "find_another"}:
            raise ValueError("response must be 'accept' or 'find_another'")

        try:
            with self.observer.operation(
                thread_id=thread_id,
                name="trip-search-resume",
                observation_type="agent",
                input_data={"response": response},
            ) as operation:
                final_state = await self.graph.ainvoke(
                    Command(resume=response),
                    self._config(thread_id),
                )
                result = self._result_from_state(final_state)
                self._record_pause_if_needed(result)
                operation.set_output(self._result_summary(result))
                return result
        finally:
            self.observer.flush()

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

    @staticmethod
    def _result_summary(result: TripPlanResult) -> dict:
        """Expose the final decision without duplicating every persisted field."""

        return {
            "status": result.status,
            "thread_id": result.thread_id,
            "destinations_tried": [candidate.destination for candidate in result.candidates],
            "recommendation": (
                result.recommended_candidate.destination
                if result.recommended_candidate is not None
                else None
            ),
        }

    def _record_pause_if_needed(self, result: TripPlanResult) -> None:
        """Record a real pause once, after LangGraph has returned control."""

        candidate = result.recommended_candidate
        if result.status != "awaiting_approval" or candidate is None or result.thread_id is None:
            return
        self.observer.record(
            thread_id=result.thread_id,
            event_type="interrupt",
            name="human_review",
            destination=candidate.destination,
            data={"allowed_responses": ["accept", "find_another"]},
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
