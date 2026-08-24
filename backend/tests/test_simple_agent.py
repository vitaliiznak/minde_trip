from datetime import date, datetime
from decimal import Decimal

import pytest

from app.agent.simple import SimpleTripAgent, estimate_transport_cost, evaluate_constraints
from app.models.trip import CandidateTrip, TransportOption, TripRequest, WeatherResult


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


def test_evaluate_constraints_accepts_a_candidate_inside_every_limit() -> None:
    results = evaluate_constraints(
        TripRequest(date=date(2026, 8, 29)),
        _constraint_candidate(duration_minutes=125, max_temperature_c=24.0, transfers=1),
    )

    assert results == {
        "travel_time": True,
        "temperature": True,
        "transfers": True,
        "budget": True,
    }


@pytest.mark.parametrize(
    ("kwargs", "max_travel_minutes", "expected_failures"),
    [
        ({"duration_minutes": 181}, 180, {"travel_time"}),
        ({"max_temperature_c": 15.0}, 180, {"temperature"}),
        ({"transfers": 3}, 180, {"transfers"}),
        ({"duration_minutes": 400}, 500, {"budget"}),
    ],
)
def test_evaluate_constraints_fails_each_hard_limit(
    kwargs: dict,
    max_travel_minutes: int,
    expected_failures: set[str],
) -> None:
    request = TripRequest(date=date(2026, 8, 29), max_travel_minutes=max_travel_minutes)
    results = evaluate_constraints(request, _constraint_candidate(**kwargs))

    assert {name for name, passed in results.items() if not passed} == expected_failures


def test_evaluate_constraints_skips_optional_limits_when_unset() -> None:
    request = TripRequest(
        date=date(2026, 8, 29),
        min_temperature_c=None,
        max_transfers=None,
    )
    results = evaluate_constraints(
        request,
        _constraint_candidate(max_temperature_c=5.0, transfers=8),
    )

    assert results["temperature"] is True
    assert results["transfers"] is True


def _constraint_candidate(
    *,
    duration_minutes: int = 60,
    max_temperature_c: float = 24.0,
    transfers: int = 0,
) -> CandidateTrip:
    return CandidateTrip(
        destination="Lucerne",
        weather=WeatherResult(
            location="Lucerne",
            date=date(2026, 8, 29),
            max_temperature_c=max_temperature_c,
            min_temperature_c=10.0,
            precipitation_mm=0.0,
            precipitation_probability=0.0,
            summary="clear sky",
        ),
        transport=TransportOption(
            origin="Zurich",
            destination="Lucerne",
            departure=datetime(2026, 8, 29, 9, 0),
            arrival=datetime(2026, 8, 29, 11, 5),
            duration_minutes=duration_minutes,
            transfers=transfers,
            products=["IC"],
        ),
        estimated_transport_cost_chf=estimate_transport_cost(duration_minutes),
        constraint_results={},
        accepted=False,
    )
