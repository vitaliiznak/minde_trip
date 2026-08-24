"""Two deterministic destination-selection policies for one fair experiment."""

from collections.abc import Sequence

from app.agent.planner import SequentialPlanner
from app.models.planner import PlannerDecision
from app.models.trip import CandidateTrip, TripRequest


class PlannerV1(SequentialPlanner):
    """Baseline: choose the next city in the supplied controlled order."""

    version = "planner_v1"


class PlannerV2(SequentialPlanner):
    """Preference-aware policy that ranks controlled cities before investigation.

    It is deliberately normal Python, not an LLM.  This keeps the eval suite
    deterministic while demonstrating a fair planner-policy experiment.
    """

    version = "planner_v2"
    destination_tags = {
        "Lucerne": {"lake", "old town"},
        "Bern": {"old town", "capital"},
        "Basel": {"old town", "museum"},
        "Lausanne": {"lake", "old town"},
        "Lugano": {"lake", "old town"},
        "Montreux": {"lake", "old town"},
        "Interlaken": {"lake", "mountains"},
        "St. Gallen": {"old town"},
    }

    async def choose_destination(
        self,
        request: TripRequest,
        remaining: Sequence[str],
        destinations_tried: Sequence[str],
        candidates: Sequence[CandidateTrip],
    ) -> PlannerDecision:
        del destinations_tried, candidates
        preferences = {preference.lower() for preference in request.preferences}
        destination = max(
            remaining,
            key=lambda city: len(preferences & self.destination_tags.get(city, set())),
        )
        return PlannerDecision(
            action="investigate",
            destination=destination,
            reason="Highest count of matching preference tags among remaining cities.",
            confidence=1.0,
        )
