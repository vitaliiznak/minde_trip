"""Typed data exchanged by the trip-planning application."""

from app.models.trip import (
    CandidateTrip,
    TransportOption,
    TripPlanResult,
    TripRequest,
    WeatherResult,
)

__all__ = [
    "CandidateTrip",
    "TransportOption",
    "TripPlanResult",
    "TripRequest",
    "WeatherResult",
]
