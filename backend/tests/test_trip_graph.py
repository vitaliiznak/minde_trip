from datetime import date, datetime

import pytest

from app.agent.graph import MAX_DESTINATIONS, MAX_GRAPH_STEPS, LangGraphTripAgent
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
async def test_graph_loops_from_rejected_lucerne_to_accepted_lugano() -> None:
    weather_client = FakeWeatherClient({"Lucerne": 15.0, "Lugano": 24.0})
    transport_client = FakeTransportClient({"Lucerne": 62, "Lugano": 125})
    agent = LangGraphTripAgent(weather_client, transport_client, ("Lucerne", "Lugano"))

    result = await agent.plan(TripRequest(date=date(2026, 8, 29)))

    assert result.status == "awaiting_approval"
    assert [candidate.destination for candidate in result.candidates] == ["Lucerne", "Lugano"]
    assert result.candidates[0].accepted is False
    assert result.recommended_candidate is not None
    assert result.recommended_candidate.destination == "Lugano"
    assert weather_client.calls == ["Lucerne", "Lugano"]
    assert transport_client.calls == ["Lucerne", "Lugano"]


@pytest.mark.asyncio
async def test_graph_ends_with_no_match_when_every_destination_is_rejected() -> None:
    agent = LangGraphTripAgent(
        FakeWeatherClient({"Lucerne": 15.0}),
        FakeTransportClient({"Lucerne": 62}),
        ("Lucerne",),
    )

    result = await agent.plan(TripRequest(date=date(2026, 8, 29)))

    assert result.status == "no_match"
    assert result.recommended_candidate is None
    assert result.candidates[0].accepted is False


@pytest.mark.asyncio
async def test_graph_stops_after_the_maximum_number_of_destinations() -> None:
    destinations = (
        "Lucerne",
        "Bern",
        "Basel",
        "Lausanne",
        "Lugano",
        "Montreux",
        "Interlaken",
        "St. Gallen",
    )
    temperatures = {destination: 15.0 for destination in destinations}
    durations = {destination: 60 for destination in destinations}
    agent = LangGraphTripAgent(
        FakeWeatherClient(temperatures),
        FakeTransportClient(durations),
        destinations,
    )

    result = await agent.plan(TripRequest(date=date(2026, 8, 29)))

    assert result.status == "no_match"
    assert [candidate.destination for candidate in result.candidates] == list(
        destinations[:MAX_DESTINATIONS]
    )
    assert MAX_GRAPH_STEPS == 20
