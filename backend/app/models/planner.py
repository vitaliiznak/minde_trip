"""Structured outputs for the Phase 3.5 OpenAI planner calls."""

from typing import Literal

from pydantic import BaseModel, Field


class PlannerDecision(BaseModel):
    """What the destination-selection LLM is allowed to return.

    ``action`` is part of the spec's planner schema.  The choose_destination
    node only accepts ``investigate`` plus a remaining city.  Hard-constraint
    accept/reject is never this model's job.
    """

    action: Literal["investigate", "accept", "finish_no_match"]
    destination: str | None = None
    reason: str
    confidence: float = Field(ge=0, le=1)


class TripRecommendation(BaseModel):
    """User-facing prose written after Python has already accepted a candidate."""

    summary: str
    preference_fit: str
