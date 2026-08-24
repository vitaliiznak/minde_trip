"""Typed evaluation results and a compact, comparable aggregate report."""

from __future__ import annotations

from statistics import mean

from pydantic import BaseModel


class CaseResult(BaseModel):
    case_name: str
    planner_version: str
    expected_destination: str | None
    actual_destination: str | None
    correct: bool
    constraint_violation: bool
    destinations_investigated: int
    graph_steps: int
    llm_calls: int
    tool_calls: int


class PlannerMetrics(BaseModel):
    planner_version: str
    cases: int
    correct_destinations: int
    correct_destination_rate: float
    constraint_violations: int
    constraint_violation_rate: float
    average_destinations_investigated: float
    average_graph_steps: float
    average_llm_calls: float
    average_tool_calls: float


class ExperimentReport(BaseModel):
    results: list[CaseResult]
    metrics: list[PlannerMetrics]


def summarize(results: list[CaseResult], planner_version: str) -> PlannerMetrics:
    """Aggregate metrics for one planner over exactly the same case list."""

    if not results:
        raise ValueError("cannot summarize an empty evaluation run")
    count = len(results)
    return PlannerMetrics(
        planner_version=planner_version,
        cases=count,
        correct_destinations=sum(result.correct for result in results),
        correct_destination_rate=sum(result.correct for result in results) / count,
        constraint_violations=sum(result.constraint_violation for result in results),
        constraint_violation_rate=sum(result.constraint_violation for result in results) / count,
        average_destinations_investigated=mean(
            result.destinations_investigated for result in results
        ),
        average_graph_steps=mean(result.graph_steps for result in results),
        average_llm_calls=mean(result.llm_calls for result in results),
        average_tool_calls=mean(result.tool_calls for result in results),
    )


def format_comparison(report: ExperimentReport) -> str:
    """Format an intentionally small table suitable for a terminal walkthrough."""

    if len(report.metrics) != 2:
        raise ValueError("comparison formatting expects exactly two planners")
    first, second = report.metrics
    rows = [
        ("Correct destination", f"{first.correct_destination_rate:.0%}", f"{second.correct_destination_rate:.0%}"),
        ("Constraint violations", f"{first.constraint_violation_rate:.0%}", f"{second.constraint_violation_rate:.0%}"),
        ("Avg cities tried", f"{first.average_destinations_investigated:.1f}", f"{second.average_destinations_investigated:.1f}"),
        ("Avg graph steps", f"{first.average_graph_steps:.1f}", f"{second.average_graph_steps:.1f}"),
        ("Avg LLM calls", f"{first.average_llm_calls:.1f}", f"{second.average_llm_calls:.1f}"),
        ("Avg tool calls", f"{first.average_tool_calls:.1f}", f"{second.average_tool_calls:.1f}"),
    ]
    lines = [f"{'Metric':<24} {first.planner_version:>12} {second.planner_version:>12}"]
    lines.extend(f"{label:<24} {left:>12} {right:>12}" for label, left, right in rows)
    return "\n".join(lines)
