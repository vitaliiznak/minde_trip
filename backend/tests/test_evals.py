import pytest

from app.evals.dataset import EVAL_CASES
from app.evals.metrics import format_comparison
from app.evals.planners import PlannerV1
from app.evals.runner import compare_planners, run_planner
from app.observability import InMemoryTripObserver


@pytest.mark.asyncio
async def test_eval_dataset_compares_two_policies_over_the_same_ten_mocked_cases() -> None:
    report = await compare_planners()
    v1, v2 = report.metrics

    assert len(EVAL_CASES) == 10
    assert len(report.results) == 20
    assert v1.planner_version == "planner_v1"
    assert v2.planner_version == "planner_v2"
    assert v1.correct_destinations == 6
    assert v2.correct_destinations == 10
    assert v1.constraint_violations == 0
    assert v2.constraint_violations == 0
    assert v1.average_llm_calls == 0
    assert v2.average_llm_calls == 0
    assert v1.average_tool_calls > 0
    assert v2.average_tool_calls > 0


@pytest.mark.asyncio
async def test_no_match_case_is_correct_without_a_constraint_violation() -> None:
    report = await compare_planners()
    results = [
        result
        for result in report.results
        if result.case_name == "no_city_meets_temperature"
    ]

    assert len(results) == 2
    assert all(result.actual_destination is None for result in results)
    assert all(result.correct for result in results)
    assert all(not result.constraint_violation for result in results)


@pytest.mark.asyncio
async def test_comparison_report_contains_the_safety_metric() -> None:
    report = await compare_planners()
    comparison = format_comparison(report)

    assert "Correct destination" in comparison
    assert "Constraint violations" in comparison
    assert "Avg tool calls" in comparison


@pytest.mark.asyncio
async def test_compare_planners_accepts_injected_policies() -> None:
    report = await compare_planners(
        first=PlannerV1(),
        first_version="left",
        second=PlannerV1(),
        second_version="right",
    )

    assert [metric.planner_version for metric in report.metrics] == ["left", "right"]
    assert report.metrics[0].correct_destinations == report.metrics[1].correct_destinations


@pytest.mark.asyncio
async def test_run_planner_records_on_an_injected_observer() -> None:
    observer = InMemoryTripObserver()
    case = EVAL_CASES[0]
    await run_planner(
        PlannerV1(),
        planner_version="observer-check",
        cases=[case],
        observer=observer,
    )

    traces = [
        observer.get_trace(thread_id)
        for thread_id in observer._events_by_thread
        if thread_id.startswith("eval-observer-check-")
    ]
    assert len(traces) == 1
    assert any(event.event_type == "tool_started" for event in traces[0].events)
