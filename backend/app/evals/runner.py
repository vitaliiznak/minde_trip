"""Run both planner policies against the same mocked graph cases."""

from __future__ import annotations

from collections.abc import Iterable
from uuid import uuid4

from app.agent.graph import LangGraphTripAgent
from app.agent.planner import DestinationPlanner
from app.evals.dataset import EVAL_CASES, EvalCase
from app.evals.metrics import CaseResult, ExperimentReport, summarize
from app.evals.planners import PlannerV1, PlannerV2
from app.evals.providers import MockTransportProvider, MockWeatherProvider
from app.observability import InMemoryTripObserver, TripObserver


async def run_planner(
    planner: DestinationPlanner,
    *,
    planner_version: str,
    cases: Iterable[EvalCase] = EVAL_CASES,
    observer: TripObserver | None = None,
) -> list[CaseResult]:
    """Evaluate a freshly created planner against every fixed case."""

    results: list[CaseResult] = []
    for case in cases:
        case_observer = observer or InMemoryTripObserver()
        agent = LangGraphTripAgent(
            MockWeatherProvider(case),  # type: ignore[arg-type]
            MockTransportProvider(case),  # type: ignore[arg-type]
            destinations=case.destinations,
            planner=planner,
            observer=case_observer,
        )
        thread_id = f"eval-{planner_version}-{case.name}-{uuid4()}"
        trip_result = await agent.start(case.request, thread_id)
        snapshot = await agent.graph.aget_state(agent._config(thread_id))
        events = case_observer.get_trace(thread_id).events
        actual_destination = (
            trip_result.recommended_candidate.destination
            if trip_result.recommended_candidate is not None
            else None
        )
        results.append(
            CaseResult(
                case_name=case.name,
                planner_version=planner_version,
                expected_destination=case.expected_destination,
                actual_destination=actual_destination,
                correct=actual_destination == case.expected_destination,
                constraint_violation=(
                    trip_result.recommended_candidate is not None
                    and not trip_result.recommended_candidate.accepted
                ),
                destinations_investigated=len(trip_result.candidates),
                graph_steps=snapshot.values["graph_steps"],
                llm_calls=sum(event.event_type == "generation_started" for event in events),
                tool_calls=sum(event.event_type == "tool_started" for event in events),
            )
        )
    return results


async def compare_planners(
    cases: Iterable[EvalCase] = EVAL_CASES,
    *,
    first: DestinationPlanner | None = None,
    first_version: str | None = None,
    second: DestinationPlanner | None = None,
    second_version: str | None = None,
    observer: TripObserver | None = None,
) -> ExperimentReport:
    """Run a fair two-planner comparison: same cases, graph, tools, and limits."""

    left = first or PlannerV1()
    right = second or PlannerV2()
    left_version = first_version or getattr(left, "version", PlannerV1.version)
    right_version = second_version or getattr(right, "version", PlannerV2.version)
    case_list = tuple(cases)
    left_results = await run_planner(
        left,
        planner_version=left_version,
        cases=case_list,
        observer=observer,
    )
    right_results = await run_planner(
        right,
        planner_version=right_version,
        cases=case_list,
        observer=observer,
    )
    return ExperimentReport(
        results=[*left_results, *right_results],
        metrics=[
            summarize(left_results, left_version),
            summarize(right_results, right_version),
        ],
    )
