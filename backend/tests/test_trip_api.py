from datetime import date, datetime

import pytest
from fastapi.testclient import TestClient

from app.agent.planner import ScriptedPlanner
from app.api.trips import TripService
from app.main import create_app
from app.models.trip import TransportOption, TripRequest, WeatherResult
from app.observability import InMemoryTripObserver


class FakeWeatherClient:
    async def get_weather(self, city: str, requested_date: date) -> WeatherResult:
        return WeatherResult(
            location=city,
            date=requested_date,
            max_temperature_c=15.0 if city == "Lucerne" else 25.0,
            min_temperature_c=10.0,
            precipitation_mm=0.0,
            precipitation_probability=0.0,
            summary="clear sky",
        )


class FakeTransportClient:
    async def search_connections(
        self, origin: str, destination: str, requested_date: date
    ) -> TransportOption:
        return TransportOption(
            origin=origin,
            destination=destination,
            departure=datetime(2026, 8, 29, 9, 0),
            arrival=datetime(2026, 8, 29, 10, 0),
            duration_minutes=60,
            transfers=0,
            products=["IC"],
        )


def service() -> TripService:
    return TripService(
        FakeWeatherClient(),  # type: ignore[arg-type]
        FakeTransportClient(),  # type: ignore[arg-type]
        destinations=("Lucerne", "Lugano"),
        planner_factory=lambda: ScriptedPlanner(["Lucerne", "Lugano"]),
        observer_factory=InMemoryTripObserver,
    )


@pytest.mark.asyncio
async def test_service_exposes_safe_polling_state_events_and_human_resume() -> None:
    trip_service = service()
    initial = await trip_service.start(TripRequest(date=date(2026, 8, 29)))

    assert initial.status == "planning"
    await trip_service.wait_for_idle(initial.thread_id)
    paused = await trip_service.state(initial.thread_id)

    assert paused.status == "awaiting_approval"
    assert paused.current_node == "human_review"
    assert paused.destinations_tried == ["Lucerne", "Lugano"]
    assert paused.candidates[0].accepted is False
    assert paused.recommended_candidate is not None
    assert paused.recommended_candidate.destination == "Lugano"
    assert any(event.event_type == "constraint_failed" for event in await trip_service.events(initial.thread_id))

    planning_again = await trip_service.reject(initial.thread_id)
    assert planning_again.status == "planning"
    await trip_service.wait_for_idle(initial.thread_id)
    final = await trip_service.state(initial.thread_id)

    assert final.status == "no_match"
    assert final.candidates[1].user_approved is False


def test_health_endpoint_is_available_without_starting_a_trip() -> None:
    with TestClient(create_app(service())) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
