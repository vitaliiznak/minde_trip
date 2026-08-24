"""Run the Phase 8 planner experiment.

Run from backend/:
    uv run python scripts/demo_phase_8.py
    uv run python scripts/demo_phase_8.py --live

The default run compares two deterministic Python policies.  ``--live`` keeps
the same mocked weather/transport cases and compares ``planner_v2`` with
``OpenAIPlanner``.  That path requires OPENAI_API_KEY.  The model is
``OPENAI_MODEL`` or ``gpt-5.6-luna``.  When LANGFUSE_PUBLIC_KEY and
LANGFUSE_SECRET_KEY are set, ``--live`` also forwards one trace per eval case.
"""

import asyncio
import os
import sys

from app.agent.planner import OpenAIPlanner
from app.evals.metrics import format_comparison
from app.evals.planners import PlannerV2
from app.evals.runner import compare_planners
from app.observability import create_trip_observer, langfuse_is_configured


async def main(live: bool) -> None:
    if live:
        if not os.getenv("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is required for --live")
        openai_planner = OpenAIPlanner()
        observer = create_trip_observer(tags=["eval"])
        print(
            "Live evals: 10 cases, mocked weather and transport, "
            f"planner_v2 vs OpenAIPlanner ({openai_planner.model_name})"
        )
        print(f"observer: {type(observer).__name__}")
        if langfuse_is_configured():
            print("Forwarding one Langfuse trace per eval case.\n")
        else:
            print("Langfuse credentials are not set; traces stay local.\n")
        report = await compare_planners(
            first=PlannerV2(),
            first_version=PlannerV2.version,
            second=openai_planner,
            second_version="openai",
            observer=observer,
        )
        observer.flush()
    else:
        print("Deterministic evals: 10 cases, mocked weather and transport, no OpenAI calls\n")
        report = await compare_planners()

    print(format_comparison(report))
    left_version, right_version = (metric.planner_version for metric in report.metrics)
    print("\nPer-case differences:")
    for result in report.results:
        if result.planner_version != right_version:
            continue
        left = next(
            item
            for item in report.results
            if item.planner_version == left_version and item.case_name == result.case_name
        )
        if left.actual_destination != result.actual_destination:
            print(
                f"{result.case_name}: "
                f"{left_version}={left.actual_destination!r}, "
                f"{right_version}={result.actual_destination!r}, "
                f"expected={result.expected_destination!r}"
            )


if __name__ == "__main__":
    asyncio.run(main(live="--live" in sys.argv))
