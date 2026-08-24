from datetime import date, datetime
from typing import cast

import pytest

from app.agent.graph import (
    MAX_DESTINATIONS,
    LangGraphTripAgent,
    TripState,
    can_investigate_another_destination,
    create_checkpointer,
    replace_candidate,
)
from app.agent.planner import ScriptedPlanner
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
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def search_connections(
        self, origin: str, destination: str, requested_date: date
    ) -> TransportOption:
        self.calls.append(destination)
        return TransportOption(
            origin=origin,
            destination=destination,
            departure=datetime(2026, 8, 29, 9, 0),
            arrival=datetime(2026, 8, 29, 10, 0),
            duration_minutes=60,
            transfers=0,
            products=["IC"],
        )


def request() -> TripRequest:
    return TripRequest(date=date(2026, 8, 29), preferences=["lake"])


@pytest.mark.asyncio
async def test_run_pauses_then_completes_after_accepting_same_thread() -> None:
    agent = LangGraphTripAgent(
        FakeWeatherClient({"Lucerne": 24.0}),
        FakeTransportClient(),
        ("Lucerne",),
    )
    thread_id = "accept-lucerne"

    paused = await agent.start(request(), thread_id)

    assert paused.status == "awaiting_approval"
    assert paused.thread_id == thread_id
    assert paused.recommended_candidate is not None
    assert paused.recommended_candidate.user_approved is None
    checkpoint = await agent.graph.aget_state(agent._config(thread_id))
    assert checkpoint.values["status"] == "awaiting_approval"

    completed = await agent.resume(thread_id, "accept")

    assert completed.status == "completed"
    assert completed.thread_id == thread_id
    assert completed.recommended_candidate is not None
    assert completed.recommended_candidate.user_approved is True
    assert completed.candidates[0].user_approved is True


@pytest.mark.asyncio
async def test_find_another_marks_current_candidate_rejected_and_loops() -> None:
    agent = LangGraphTripAgent(
        FakeWeatherClient({"Lucerne": 24.0, "Lugano": 25.0}),
        FakeTransportClient(),
        ("Lucerne", "Lugano"),
        planner=ScriptedPlanner(["Lucerne", "Lugano"]),
    )
    thread_id = "find-another"

    first_review = await agent.start(request(), thread_id)
    second_review = await agent.resume(thread_id, "find_another")

    assert first_review.status == "awaiting_approval"
    assert second_review.status == "awaiting_approval"
    assert [candidate.destination for candidate in second_review.candidates] == ["Lucerne", "Lugano"]
    assert second_review.candidates[0].accepted is True
    assert second_review.candidates[0].user_approved is False
    assert second_review.recommended_candidate is not None
    assert second_review.recommended_candidate.destination == "Lugano"
    assert second_review.recommended_candidate.user_approved is None

    completed = await agent.resume(thread_id, "accept")
    assert completed.status == "completed"
    assert completed.recommended_candidate is not None
    assert completed.recommended_candidate.destination == "Lugano"
    assert completed.recommended_candidate.user_approved is True


@pytest.mark.asyncio
async def test_interrupt_payload_names_the_paused_thread_and_allowed_answers() -> None:
    agent = LangGraphTripAgent(
        FakeWeatherClient({"Lucerne": 24.0}),
        FakeTransportClient(),
        ("Lucerne",),
    )
    thread_id = "interrupt-payload"

    await agent.start(request(), thread_id)
    checkpoint = await agent.graph.aget_state(agent._config(thread_id))

    assert checkpoint.next == ("human_review",)
    assert len(checkpoint.interrupts) == 1
    payload = checkpoint.interrupts[0].value
    assert payload["type"] == "human_review"
    assert payload["thread_id"] == thread_id
    assert payload["allowed_responses"] == ["accept", "find_another"]
    assert payload["candidate"]["destination"] == "Lucerne"
    assert payload["recommendation"]["summary"]


@pytest.mark.asyncio
async def test_resume_does_not_recall_weather_or_transport() -> None:
    weather_client = FakeWeatherClient({"Lucerne": 24.0})
    transport_client = FakeTransportClient()
    agent = LangGraphTripAgent(weather_client, transport_client, ("Lucerne",))
    thread_id = "no-refetch"

    await agent.start(request(), thread_id)
    await agent.resume(thread_id, "accept")

    assert weather_client.calls == ["Lucerne"]
    assert transport_client.calls == ["Lucerne"]


@pytest.mark.asyncio
async def test_new_agent_resumes_from_the_shared_checkpointer() -> None:
    checkpointer = create_checkpointer()
    thread_id = "shared-saver"
    first_agent = LangGraphTripAgent(
        FakeWeatherClient({"Lucerne": 24.0}),
        FakeTransportClient(),
        ("Lucerne",),
        checkpointer=checkpointer,
    )

    paused = await first_agent.start(request(), thread_id)
    assert paused.status == "awaiting_approval"

    second_agent = LangGraphTripAgent(
        FakeWeatherClient({"Lucerne": 24.0}),
        FakeTransportClient(),
        ("Lucerne",),
        checkpointer=checkpointer,
    )
    completed = await second_agent.resume(thread_id, "accept")

    assert completed.status == "completed"
    assert completed.thread_id == thread_id
    assert completed.recommended_candidate is not None
    assert completed.recommended_candidate.destination == "Lucerne"
    assert completed.recommended_candidate.user_approved is True


@pytest.mark.asyncio
async def test_two_threads_keep_separate_approval_state() -> None:
    agent = LangGraphTripAgent(
        FakeWeatherClient({"Lucerne": 24.0}),
        FakeTransportClient(),
        ("Lucerne",),
    )

    await agent.start(request(), "thread-alpha")
    await agent.start(request(), "thread-beta")
    completed_alpha = await agent.resume("thread-alpha", "accept")
    beta = await agent.graph.aget_state(agent._config("thread-beta"))

    assert completed_alpha.status == "completed"
    assert completed_alpha.recommended_candidate is not None
    assert completed_alpha.recommended_candidate.user_approved is True
    assert beta.values["status"] == "awaiting_approval"
    assert beta.values["recommended_candidate"] is not None
    assert beta.values["recommended_candidate"].user_approved is None


@pytest.mark.asyncio
async def test_find_another_on_the_last_city_ends_with_no_match() -> None:
    agent = LangGraphTripAgent(
        FakeWeatherClient({"Lucerne": 24.0}),
        FakeTransportClient(),
        ("Lucerne",),
    )
    thread_id = "last-city"

    paused = await agent.start(request(), thread_id)
    result = await agent.resume(thread_id, "find_another")

    assert paused.status == "awaiting_approval"
    assert result.status == "no_match"
    assert result.recommended_candidate is None
    assert result.recommendation is None
    assert result.candidates[0].accepted is True
    assert result.candidates[0].user_approved is False


@pytest.mark.asyncio
async def test_find_another_then_hard_constraint_failure_ends_with_no_match() -> None:
    agent = LangGraphTripAgent(
        FakeWeatherClient({"Lucerne": 24.0, "Lugano": 15.0}),
        FakeTransportClient(),
        ("Lucerne", "Lugano"),
        planner=ScriptedPlanner(["Lucerne", "Lugano"]),
    )
    thread_id = "reject-then-cold"

    await agent.start(request(), thread_id)
    result = await agent.resume(thread_id, "find_another")

    assert result.status == "no_match"
    assert [candidate.destination for candidate in result.candidates] == ["Lucerne", "Lugano"]
    assert result.candidates[0].accepted is True
    assert result.candidates[0].user_approved is False
    assert result.candidates[1].accepted is False
    assert result.recommended_candidate is None


@pytest.mark.asyncio
async def test_start_rejects_a_blank_thread_id() -> None:
    agent = LangGraphTripAgent(
        FakeWeatherClient({"Lucerne": 24.0}),
        FakeTransportClient(),
        ("Lucerne",),
    )

    with pytest.raises(ValueError, match="thread_id must not be blank"):
        await agent.start(request(), "   ")


@pytest.mark.asyncio
async def test_resume_rejects_an_unknown_response() -> None:
    agent = LangGraphTripAgent(
        FakeWeatherClient({"Lucerne": 24.0}),
        FakeTransportClient(),
        ("Lucerne",),
    )

    with pytest.raises(ValueError, match="response must be"):
        await agent.resume("unused", "maybe")  # type: ignore[arg-type]


def test_replace_candidate_updates_only_the_matching_destination() -> None:
    lucerne = _candidate("Lucerne")
    lugano = _candidate("Lugano")
    updated_lucerne = lucerne.model_copy(update={"user_approved": False})

    replaced = replace_candidate([lucerne, lugano], updated_lucerne)

    assert replaced[0].user_approved is False
    assert replaced[1] is lugano
    assert replaced[1].user_approved is None


def test_can_investigate_another_destination_stops_when_cities_or_limit_are_exhausted() -> None:
    remaining = cast(
        TripState,
        {
            "available_destinations": ["Lucerne", "Lugano"],
            "destinations_tried": ["Lucerne"],
        },
    )
    exhausted = cast(
        TripState,
        {
            "available_destinations": ["Lucerne", "Lugano"],
            "destinations_tried": ["Lucerne", "Lugano"],
        },
    )
    at_limit = cast(
        TripState,
        {
            "available_destinations": ["A", "B", "C", "D", "E", "F"],
            "destinations_tried": ["A", "B", "C", "D", "E"],
        },
    )

    assert can_investigate_another_destination(remaining) is True
    assert can_investigate_another_destination(exhausted) is False
    assert can_investigate_another_destination(at_limit) is False
    assert MAX_DESTINATIONS == 5


def _candidate(destination: str) -> CandidateTrip:
    return CandidateTrip(
        destination=destination,
        weather=WeatherResult(
            location=destination,
            date=date(2026, 8, 29),
            max_temperature_c=24.0,
            min_temperature_c=10.0,
            precipitation_mm=0.0,
            precipitation_probability=0.0,
            summary="clear sky",
        ),
        transport=TransportOption(
            origin="Zurich",
            destination=destination,
            departure=datetime(2026, 8, 29, 9, 0),
            arrival=datetime(2026, 8, 29, 10, 0),
            duration_minutes=60,
            transfers=0,
            products=["IC"],
        ),
        estimated_transport_cost_chf="25.00",
        constraint_results={"travel_time": True, "temperature": True, "transfers": True, "budget": True},
        accepted=True,
    )
