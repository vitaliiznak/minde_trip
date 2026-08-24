"""Destination-selection and recommendation policies for the trip graph.

Phase 3 used a fixed city order.  Phase 3.5 keeps that as ``SequentialPlanner``
and adds ``OpenAIPlanner`` for the two subjective decisions: which remaining
city to investigate next, and how to describe an already-accepted candidate.
Constraint evaluation stays in ordinary Python.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Protocol

from openai import AsyncOpenAI

from app.models.planner import PlannerDecision, TripRecommendation
from app.models.trip import CandidateTrip, TripRequest
from app.retry import REQUEST_TIMEOUT_SECONDS, retry_async

DESTINATION_CHOICE_SYSTEM = """You choose the next Swiss day-trip destination to investigate.

Rules:
- Pick exactly one city from remaining_destinations.
- Never pick a city listed in destinations_tried.
- Set action to "investigate" and set destination to that city.
- Do not decide whether weather, travel time, transfers, or budget will pass.
  Those checks happen later in Python after real API calls.
- Use preferences only to decide which remaining city is most worth investigating next.
- If previous_candidates is not empty, use the failed constraint_results to avoid
  repeating a city that already missed a hard limit.
"""

RECOMMENDATION_SYSTEM = """Write a short recommendation for a day trip that already passed every hard constraint.

Rules:
- Do not re-check travel time, temperature, transfers, or budget.
- Assume those values are already acceptable.
- Explain why the destination fits the traveler's preferences.
"""


def remaining_destinations(
    available_destinations: Sequence[str],
    destinations_tried: Sequence[str],
) -> list[str]:
    """Return controlled cities that have not been investigated yet."""

    return [city for city in available_destinations if city not in destinations_tried]


def _candidate_brief(candidate: CandidateTrip) -> dict:
    return {
        "destination": candidate.destination,
        "accepted": candidate.accepted,
        "constraint_results": candidate.constraint_results,
        "max_temperature_c": candidate.weather.max_temperature_c,
        "weather_summary": candidate.weather.summary,
        "duration_minutes": candidate.transport.duration_minutes,
        "transfers": candidate.transport.transfers,
        "estimated_transport_cost_chf": str(candidate.estimated_transport_cost_chf),
    }


def build_destination_choice_messages(
    request: TripRequest,
    remaining: Sequence[str],
    destinations_tried: Sequence[str],
    candidates: Sequence[CandidateTrip],
) -> list[dict[str, str]]:
    """Build the exact OpenAI messages for one destination-selection call."""

    payload = {
        "request": request.model_dump(mode="json"),
        "remaining_destinations": list(remaining),
        "destinations_tried": list(destinations_tried),
        "previous_candidates": [_candidate_brief(candidate) for candidate in candidates],
    }
    return [
        {"role": "system", "content": DESTINATION_CHOICE_SYSTEM},
        {"role": "user", "content": json.dumps(payload, indent=2)},
    ]


def build_recommendation_messages(
    request: TripRequest,
    candidate: CandidateTrip,
) -> list[dict[str, str]]:
    """Build the exact OpenAI messages for the post-accept recommendation call."""

    payload = {
        "request": request.model_dump(mode="json"),
        "accepted_candidate": _candidate_brief(candidate),
    }
    return [
        {"role": "system", "content": RECOMMENDATION_SYSTEM},
        {"role": "user", "content": json.dumps(payload, indent=2)},
    ]


class DestinationPlanner(Protocol):
    """Replaceable policy used by the choose_destination and recommend nodes."""

    async def choose_destination(
        self,
        request: TripRequest,
        remaining: Sequence[str],
        destinations_tried: Sequence[str],
        candidates: Sequence[CandidateTrip],
    ) -> PlannerDecision: ...

    async def write_recommendation(
        self,
        request: TripRequest,
        candidate: CandidateTrip,
    ) -> TripRecommendation: ...


class SequentialPlanner:
    """Phase 3 policy: investigate the next remaining city in list order."""

    async def choose_destination(
        self,
        request: TripRequest,
        remaining: Sequence[str],
        destinations_tried: Sequence[str],
        candidates: Sequence[CandidateTrip],
    ) -> PlannerDecision:
        del request, destinations_tried, candidates
        destination = remaining[0]
        return PlannerDecision(
            action="investigate",
            destination=destination,
            reason="Next untried city in the controlled destination list.",
            confidence=1.0,
        )

    async def write_recommendation(
        self,
        request: TripRequest,
        candidate: CandidateTrip,
    ) -> TripRecommendation:
        return TripRecommendation(
            summary=f"{candidate.destination} satisfies every hard constraint.",
            preference_fit=(
                "Preferences were not scored by this planner; Python accepted the "
                f"first city that passed. Stored preferences: {request.preferences}."
            ),
        )


class ScriptedPlanner:
    """Predetermined destination choices for tests and the Phase 3.5 walkthrough."""

    def __init__(
        self,
        destinations: Sequence[str],
        recommendation: TripRecommendation | None = None,
    ) -> None:
        self._destinations = list(destinations)
        self._index = 0
        self._recommendation = recommendation or TripRecommendation(
            summary="Lugano is a lake city with an old town and already passed the hard limits.",
            preference_fit="Lake and old town match the stored preferences.",
        )

    async def choose_destination(
        self,
        request: TripRequest,
        remaining: Sequence[str],
        destinations_tried: Sequence[str],
        candidates: Sequence[CandidateTrip],
    ) -> PlannerDecision:
        del request, destinations_tried, candidates
        destination = self._destinations[self._index]
        self._index += 1
        if destination not in remaining:
            raise ValueError(
                f"Scripted planner chose {destination!r}, which is not remaining: {list(remaining)}"
            )
        return PlannerDecision(
            action="investigate",
            destination=destination,
            reason=f"Investigate {destination} next for the walkthrough.",
            confidence=0.9,
        )

    async def write_recommendation(
        self,
        request: TripRequest,
        candidate: CandidateTrip,
    ) -> TripRecommendation:
        del request, candidate
        return self._recommendation


class OpenAIPlanner:
    """Two structured OpenAI calls: pick a remaining city, then write a recommendation."""

    def __init__(
        self,
        client: AsyncOpenAI | None = None,
        model: str = "gpt-4o-mini",
    ) -> None:
        # The SDK's own retry is disabled so the project has one visible,
        # shared retry policy for both tool and OpenAI calls.
        self._client = client or AsyncOpenAI(
            max_retries=0,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        self._model = model

    async def choose_destination(
        self,
        request: TripRequest,
        remaining: Sequence[str],
        destinations_tried: Sequence[str],
        candidates: Sequence[CandidateTrip],
    ) -> PlannerDecision:
        messages = build_destination_choice_messages(
            request, remaining, destinations_tried, candidates
        )
        completion = await retry_async(
            lambda: self._client.beta.chat.completions.parse(
                model=self._model,
                messages=messages,
                response_format=PlannerDecision,
            ),
            timeout_seconds=REQUEST_TIMEOUT_SECONDS,
        )
        decision = completion.choices[0].message.parsed
        if decision is None:
            raise ValueError("OpenAI returned an empty PlannerDecision")
        return decision

    async def write_recommendation(
        self,
        request: TripRequest,
        candidate: CandidateTrip,
    ) -> TripRecommendation:
        messages = build_recommendation_messages(request, candidate)
        completion = await retry_async(
            lambda: self._client.beta.chat.completions.parse(
                model=self._model,
                messages=messages,
                response_format=TripRecommendation,
            ),
            timeout_seconds=REQUEST_TIMEOUT_SECONDS,
        )
        recommendation = completion.choices[0].message.parsed
        if recommendation is None:
            raise ValueError("OpenAI returned an empty TripRecommendation")
        return recommendation
