"""Pydantic models for the Phase 1 request and external API results.

These models deliberately contain data only.  Later phases will add agent state,
constraints, and recommendation logic around these stable values.
"""

from datetime import date, datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.models.planner import TripRecommendation


class TripRequest(BaseModel):
    """The objective limits a user gives the trip planner.

    These fields are inputs for deterministic constraint checks in a later phase.
    They are typed now so invalid requests are rejected at the application edge.
    """

    origin: str = "Zurich"
    date: date
    max_budget_chf: Decimal = Decimal("150")
    max_travel_minutes: int = 180
    min_temperature_c: float | None = 20
    max_transfers: int | None = 2
    preferences: list[str] = Field(default_factory=list)

    @field_validator("origin")
    @classmethod
    def origin_must_not_be_blank(cls, value: str) -> str:
        cleaned_value = value.strip()
        if not cleaned_value:
            raise ValueError("origin must not be blank")
        return cleaned_value

    @field_validator("max_budget_chf")
    @classmethod
    def budget_must_be_positive(cls, value: Decimal) -> Decimal:
        if value <= 0:
            raise ValueError("max_budget_chf must be greater than zero")
        return value

    @field_validator("max_travel_minutes")
    @classmethod
    def travel_time_must_be_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("max_travel_minutes must be greater than zero")
        return value

    @field_validator("max_transfers")
    @classmethod
    def transfers_must_not_be_negative(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError("max_transfers must not be negative")
        return value


class WeatherResult(BaseModel):
    """A normalized daily forecast returned by Open-Meteo."""

    location: str
    date: date
    max_temperature_c: float
    min_temperature_c: float
    precipitation_mm: float
    precipitation_probability: float | None
    summary: str


class TransportOption(BaseModel):
    """One daytime public-transport connection returned by the Swiss API."""

    origin: str
    destination: str
    departure: datetime
    arrival: datetime
    duration_minutes: int
    transfers: int
    products: list[str]

    @field_validator("duration_minutes")
    @classmethod
    def duration_must_be_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("duration_minutes must be greater than zero")
        return value

    @field_validator("transfers")
    @classmethod
    def transfers_must_not_be_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("transfers must not be negative")
        return value


class CandidateTrip(BaseModel):
    """One destination investigated by the simple Phase 2 agent loop.

    ``estimated_transport_cost_chf`` is deliberately synthetic.  It is useful
    for demonstrating a budget constraint, but is not an SBB fare.
    """

    destination: str
    transport: TransportOption
    weather: WeatherResult
    estimated_transport_cost_chf: Decimal
    constraint_results: dict[str, bool]
    accepted: bool
    user_approved: bool | None = None


class TripPlanResult(BaseModel):
    """The observable outcome of one complete planning run."""

    status: Literal["recommended", "awaiting_approval", "completed", "no_match"]
    candidates: list[CandidateTrip]
    recommended_candidate: CandidateTrip | None
    recommendation: TripRecommendation | None = None
    thread_id: str | None = None
