"""A small, inspectable agent loop built with ordinary Python.

Phase 2 intentionally has no LangGraph and no LLM call.  A fixed controlled
destination order makes the loop reproducible while we learn its essential
behaviour: observe a candidate, apply constraints, then decide whether to try
another candidate.  Phase 3 will preserve this logic while making the states
and transitions explicit in LangGraph.  An LLM can later replace only the
destination-selection policy, never the constraint checks below.
"""

import asyncio
from collections.abc import Sequence
from decimal import Decimal

from app.models.trip import CandidateTrip, TripPlanResult, TripRequest
from app.tools.transport import SwissTransportClient
from app.tools.weather import OpenMeteoWeatherClient


DESTINATIONS: tuple[str, ...] = (
    "Lucerne",
    "Bern",
    "Basel",
    "Lausanne",
    "Lugano",
    "Montreux",
    "Interlaken",
    "St. Gallen",
)


def estimate_transport_cost(duration_minutes: int) -> Decimal:
    """Return a synthetic, one-way transport estimate, not a real fare."""

    hours = Decimal(duration_minutes) / Decimal(60)
    return (hours * Decimal("25")).quantize(Decimal("0.01"))


def evaluate_constraints(
    request: TripRequest,
    candidate: CandidateTrip,
) -> dict[str, bool]:
    """Apply objective trip limits with deterministic Python only."""

    return {
        "travel_time": candidate.transport.duration_minutes <= request.max_travel_minutes,
        "temperature": (
            request.min_temperature_c is None
            or candidate.weather.max_temperature_c >= request.min_temperature_c
        ),
        "transfers": (
            request.max_transfers is None
            or candidate.transport.transfers <= request.max_transfers
        ),
        "budget": candidate.estimated_transport_cost_chf <= request.max_budget_chf,
    }


class SimpleTripAgent:
    """Investigate destinations until one satisfies every hard constraint.

    The loop's policy is intentionally basic: choose the next untried item in
    a controlled list.  The decision to continue is based on the observed
    constraint results, which is the core agent-loop behaviour we want to
    understand before introducing a graph framework or an LLM planner.
    """

    def __init__(
        self,
        weather_client: OpenMeteoWeatherClient,
        transport_client: SwissTransportClient,
        destinations: Sequence[str] = DESTINATIONS,
    ) -> None:
        self._weather_client = weather_client
        self._transport_client = transport_client
        self._destinations = tuple(destinations)

    async def plan(self, request: TripRequest) -> TripPlanResult:
        """Return the first acceptable candidate, or ``no_match`` when exhausted."""

        candidates: list[CandidateTrip] = []

        for destination in self._destinations:
            candidate = await self._investigate(destination, request)
            candidates.append(candidate)

            if candidate.accepted:
                return TripPlanResult(
                    status="recommended",
                    candidates=candidates,
                    recommended_candidate=candidate,
                )

        return TripPlanResult(
            status="no_match",
            candidates=candidates,
            recommended_candidate=None,
        )

    async def _investigate(self, destination: str, request: TripRequest) -> CandidateTrip:
        """Call independent APIs concurrently, then evaluate their joined result."""

        weather, transport = await asyncio.gather(
            self._weather_client.get_weather(destination, request.date),
            self._transport_client.search_connections(
                origin=request.origin,
                destination=destination,
                requested_date=request.date,
            ),
        )
        estimated_cost = estimate_transport_cost(transport.duration_minutes)
        provisional_candidate = CandidateTrip(
            destination=destination,
            weather=weather,
            transport=transport,
            estimated_transport_cost_chf=estimated_cost,
            constraint_results={},
            accepted=False,
        )
        constraint_results = evaluate_constraints(request, provisional_candidate)

        return provisional_candidate.model_copy(
            update={
                "constraint_results": constraint_results,
                "accepted": all(constraint_results.values()),
            }
        )
