"""Real and mock provider interfaces used by the deterministic eval suite."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Protocol

from app.evals.dataset import EvalCase
from app.models.trip import TransportOption, WeatherResult


class WeatherProvider(Protocol):
    async def get_weather(self, city: str, requested_date: date) -> WeatherResult: ...


class TransportProvider(Protocol):
    async def search_connections(
        self,
        origin: str,
        destination: str,
        requested_date: date,
    ) -> TransportOption: ...


class MockWeatherProvider:
    """Return the one forecast fixed in an ``EvalCase``—never call the network."""

    def __init__(self, case: EvalCase) -> None:
        self._case = case

    async def get_weather(self, city: str, requested_date: date) -> WeatherResult:
        fixture = self._case.weather[city]
        return WeatherResult(
            location=city,
            date=requested_date,
            max_temperature_c=fixture.max_temperature_c,
            min_temperature_c=fixture.min_temperature_c,
            precipitation_mm=fixture.precipitation_mm,
            precipitation_probability=fixture.precipitation_probability,
            summary=fixture.summary,
        )


class MockTransportProvider:
    """Return the one transport option fixed in an ``EvalCase``."""

    def __init__(self, case: EvalCase) -> None:
        self._case = case

    async def search_connections(
        self,
        origin: str,
        destination: str,
        requested_date: date,
    ) -> TransportOption:
        fixture = self._case.transport[destination]
        departure = datetime.combine(requested_date, time(9, 0))
        return TransportOption(
            origin=origin,
            destination=destination,
            departure=departure,
            arrival=departure + timedelta(minutes=fixture.duration_minutes),
            duration_minutes=fixture.duration_minutes,
            transfers=fixture.transfers,
            products=fixture.products,
        )
