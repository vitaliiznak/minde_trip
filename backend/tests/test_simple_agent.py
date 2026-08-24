from datetime import date, datetime
from decimal import Decimal

import pytest

from app.agent.simple import SimpleTripAgent, estimate_transport_cost
from app.models.trip import TransportOption, TripRequest, WeatherResult


class FakeWeatherClient:
    def __init__(self, temperatures: dict[str, float]) -> None:
        self.temperatures = temperatures
        self.calls: list[str] = []

    async def get_weather(self, city: str, requested_date: date) -> WeatherResult:
        self.calls.append(city)
        return WeatherResult(
            location=city,
            date=requested_date,
            max_temperature_c=self.temperatures[city],
            min_temperature_c=10.0,
            precipitation_mm=0.0,
            precipitation_probability=0.0,
            summary="clear sky",
        )


class FakeTransportClient:
    def __init__(self, durations: dict[str, int]) -> None:
        self.durations = durations
        self.calls: list[str] = []

    async def search_connections(
        self, origin: str, destination: str, requested_date: date
    ) -> TransportOption:
        self.calls.append(destination)
        return TransportOption(
            origin=origin,
            destination=destination,
            departure=datetime(2026, 8, 29, 9, 0),
            arrival=datetime(2026, 8, 29, 11, 5),
            duration_minutes=self.durations[destination],
            transfers=0,
            products=["IC"],
        )


@pytest.mark.asyncio
async def test_agent_tries_another_destination_after_a_constraint_failure() -> None:
    weather_client = FakeWeatherClient({"Lucerne": 15.0, "Lugano": 24.0})
    transport_client = FakeTransportClient({"Lucerne": 62, "Lugano": 125})
    agent = SimpleTripAgent(weather_client, transport_client, ("Lucerne", "Lugano"))

    result = await agent.plan(TripRequest(date=date(2026, 8, 29)))

    assert result.status == "recommended"
    assert [candidate.destination for candidate in result.candidates] == ["Lucerne", "Lugano"]
    assert result.candidates[0].accepted is False
    assert result.candidates[0].constraint_results["temperature"] is False
    assert result.recommended_candidate is not None
    assert result.recommended_candidate.destination == "Lugano"
    assert weather_client.calls == ["Lucerne", "Lugano"]
    assert transport_client.calls == ["Lucerne", "Lugano"]


@pytest.mark.asyncio
async def test_agent_returns_no_match_after_all_destinations_fail() -> None:
    agent = SimpleTripAgent(
        FakeWeatherClient({"Lucerne": 15.0}),
        FakeTransportClient({"Lucerne": 62}),
        ("Lucerne",),
    )

    result = await agent.plan(TripRequest(date=date(2026, 8, 29)))

    assert result.status == "no_match"
    assert result.recommended_candidate is None
    assert result.candidates[0].constraint_results["temperature"] is False


def test_synthetic_transport_cost_is_explicit_and_repeatable() -> None:
    assert estimate_transport_cost(125) == Decimal("52.08")
