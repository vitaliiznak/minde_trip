"""Small in-memory HTTP API around the checkpointed trip graph."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, cast
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.agent.graph import HumanResponse, LangGraphTripAgent, TripState
from app.agent.planner import DestinationPlanner, OpenAIPlanner, SequentialPlanner
from app.agent.simple import DESTINATIONS
from app.models.execution import ExecutionEvent
from app.models.planner import TripRecommendation
from app.models.trip import CandidateTrip, TripPlanResult, TripRequest
from app.observability import TripObserver, create_trip_observer
from app.tools.transport import SwissTransportClient
from app.tools.weather import OpenMeteoWeatherClient

router = APIRouter(prefix="/trips", tags=["trips"])
ApiTripStatus = Literal["planning", "awaiting_approval", "completed", "no_match", "error"]
PlannerFactory = Callable[[], DestinationPlanner]
ObserverFactory = Callable[[], TripObserver]


def default_observer() -> TripObserver:
    """Tag HTTP-started trips so they can be filtered separately from demos."""

    return create_trip_observer(tags=["api"])


class TripStateResponse(BaseModel):
    """The safe snapshot the frontend polls while one trip run progresses."""

    thread_id: str
    status: ApiTripStatus
    candidates: list[CandidateTrip] = Field(default_factory=list)
    recommended_candidate: CandidateTrip | None = None
    recommendation: TripRecommendation | None = None
    current_node: str | None = None
    graph_steps: int = 0
    destinations_tried: list[str] = Field(default_factory=list)
    current_destination: str | None = None
    constraint_results: dict[str, bool] = Field(default_factory=dict)
    retry_count: int = 0
    error: str | None = None


@dataclass
class TripRun:
    """The minimum server-side information needed to resume one thread."""

    agent: LangGraphTripAgent
    request: TripRequest
    observer: TripObserver
    result: TripPlanResult | None = None
    task: asyncio.Task[None] | None = None
    error: str | None = None


class TripService:
    """Own checkpointed agents for browser threads; persistence stays in memory."""

    def __init__(
        self,
        weather_client: OpenMeteoWeatherClient,
        transport_client: SwissTransportClient,
        *,
        destinations: Sequence[str] = DESTINATIONS,
        planner_factory: PlannerFactory | None = None,
        observer_factory: ObserverFactory = default_observer,
    ) -> None:
        self._weather_client = weather_client
        self._transport_client = transport_client
        self._destinations = tuple(destinations)
        self._planner_factory = planner_factory or default_planner
        self._observer_factory = observer_factory
        self._runs: dict[str, TripRun] = {}

    async def start(self, request: TripRequest) -> TripStateResponse:
        """Create a new thread and start its graph in the background."""

        thread_id = f"trip-{uuid4()}"
        observer = self._observer_factory()
        agent = LangGraphTripAgent(
            self._weather_client,
            self._transport_client,
            destinations=self._destinations,
            planner=self._planner_factory(),
            observer=observer,
        )
        run = TripRun(agent=agent, request=request, observer=observer)
        self._runs[thread_id] = run
        run.task = asyncio.create_task(self._start_graph(run, thread_id))
        return await self.state(thread_id)

    async def accept(self, thread_id: str) -> TripStateResponse:
        """Resume a paused trip after the user accepts its recommendation."""

        return await self._resume(thread_id, "accept")

    async def reject(self, thread_id: str) -> TripStateResponse:
        """Resume a paused trip and continue the graph's destination loop."""

        return await self._resume(thread_id, "find_another")

    async def state(self, thread_id: str) -> TripStateResponse:
        """Return a safe current graph snapshot without exposing checkpoint internals."""

        run = self._require_run(thread_id)
        trace = run.observer.get_trace(thread_id)
        retry_count = sum(event.event_type == "retry" for event in trace.events)

        if run.task is not None and not run.task.done():
            previous_candidates = run.result.candidates if run.result is not None else []
            return TripStateResponse(
                thread_id=thread_id,
                status="planning",
                candidates=previous_candidates,
                destinations_tried=[candidate.destination for candidate in previous_candidates],
                retry_count=retry_count,
            )

        if run.error is not None:
            return TripStateResponse(
                thread_id=thread_id,
                status="error",
                retry_count=retry_count,
                error=run.error,
            )

        if run.result is None:
            return TripStateResponse(
                thread_id=thread_id,
                status="error" if run.error else "planning",
                retry_count=retry_count,
                error=run.error,
            )

        snapshot = await run.agent.graph.aget_state(run.agent._config(thread_id))
        graph_state = cast(TripState, snapshot.values)
        current_candidate = graph_state.get("current_candidate")
        return TripStateResponse(
            thread_id=thread_id,
            status=run.result.status,
            candidates=run.result.candidates,
            recommended_candidate=run.result.recommended_candidate,
            recommendation=run.result.recommendation,
            current_node=snapshot.next[0] if snapshot.next else None,
            graph_steps=graph_state.get("graph_steps", 0),
            destinations_tried=graph_state.get("destinations_tried", []),
            current_destination=graph_state.get("current_destination"),
            constraint_results=(
                current_candidate.constraint_results if current_candidate is not None else {}
            ),
            retry_count=retry_count,
            error=run.error,
        )

    async def events(self, thread_id: str) -> list[ExecutionEvent]:
        """Return timeline events; frontend polling keeps this phase simple."""

        run = self._require_run(thread_id)
        return run.observer.get_trace(thread_id).events

    async def wait_for_idle(self, thread_id: str) -> None:
        """Test helper: wait until the current background graph invocation finishes."""

        run = self._require_run(thread_id)
        if run.task is not None:
            await run.task

    async def _resume(self, thread_id: str, response: HumanResponse) -> TripStateResponse:
        run = self._require_run(thread_id)
        if run.task is not None and not run.task.done():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Trip planning is still running.",
            )
        if run.result is None or run.result.status != "awaiting_approval":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Trip is not waiting for a human decision.",
            )

        run.task = asyncio.create_task(self._resume_graph(run, thread_id, response))
        return await self.state(thread_id)

    async def _start_graph(self, run: TripRun, thread_id: str) -> None:
        try:
            run.result = await run.agent.start(run.request, thread_id)
        except Exception as error:
            run.error = type(error).__name__

    async def _resume_graph(
        self,
        run: TripRun,
        thread_id: str,
        response: HumanResponse,
    ) -> None:
        try:
            run.result = await run.agent.resume(thread_id, response)
        except Exception as error:
            run.error = type(error).__name__

    def _require_run(self, thread_id: str) -> TripRun:
        try:
            return self._runs[thread_id]
        except KeyError as error:
            raise HTTPException(status_code=404, detail="Trip thread was not found.") from error


def default_planner() -> DestinationPlanner:
    """Use the real planner only when the user has deliberately supplied a key."""

    if os.getenv("OPENAI_API_KEY"):
        return OpenAIPlanner(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    return SequentialPlanner()


def get_trip_service(request: Request) -> TripService:
    """Fetch the one in-memory service managed by the FastAPI lifespan."""

    return cast(TripService, request.app.state.trip_service)


@router.post("", response_model=TripStateResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_trip(
    request: TripRequest,
    service: TripService = Depends(get_trip_service),
) -> TripStateResponse:
    """Start an agent run and let the frontend poll its safe state/events."""

    return await service.start(request)


@router.get("/{thread_id}", response_model=TripStateResponse)
async def get_trip(
    thread_id: str,
    service: TripService = Depends(get_trip_service),
) -> TripStateResponse:
    return await service.state(thread_id)


@router.get("/{thread_id}/events", response_model=list[ExecutionEvent])
async def get_trip_events(
    thread_id: str,
    service: TripService = Depends(get_trip_service),
) -> list[ExecutionEvent]:
    return await service.events(thread_id)


@router.post("/{thread_id}/accept", response_model=TripStateResponse)
async def accept_trip(
    thread_id: str,
    service: TripService = Depends(get_trip_service),
) -> TripStateResponse:
    return await service.accept(thread_id)


@router.post("/{thread_id}/reject", response_model=TripStateResponse)
async def reject_trip(
    thread_id: str,
    service: TripService = Depends(get_trip_service),
) -> TripStateResponse:
    return await service.reject(thread_id)
