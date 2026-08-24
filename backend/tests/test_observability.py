import asyncio
from contextlib import contextmanager
from datetime import date, datetime

import httpx
import pytest

from app.agent.graph import LangGraphTripAgent
from app.agent.planner import ScriptedPlanner
from app.models.trip import TransportOption, TripRequest, WeatherResult
from app.observability import (
    InMemoryTripObserver,
    LangfuseTripObserver,
    create_trip_observer,
    langfuse_is_configured,
)
from app.retry import RetryAttempt, retry_async


class FakeWeatherClient:
    def __init__(self, temperatures: dict[str, float]) -> None:
        self.temperatures = temperatures

    async def get_weather(self, city: str, requested_date: date) -> WeatherResult:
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


def request() -> TripRequest:
    return TripRequest(date=date(2026, 8, 29), preferences=["lake", "old town"])


@pytest.mark.asyncio
async def test_one_thread_has_safe_events_across_pause_rejection_and_resume() -> None:
    observer = InMemoryTripObserver()
    agent = LangGraphTripAgent(
        FakeWeatherClient({"Lucerne": 15.0, "Lugano": 25.0, "Montreux": 26.0}),
        FakeTransportClient(),
        ("Lucerne", "Lugano", "Montreux"),
        planner=ScriptedPlanner(["Lucerne", "Lugano", "Montreux"]),
        observer=observer,
    )
    thread_id = "observability-flow"

    first_result = await agent.start(request(), thread_id)
    paused_again = await agent.resume(thread_id, "find_another")
    completed = await agent.resume(thread_id, "accept")
    trace = observer.get_trace(thread_id)

    assert first_result.status == "awaiting_approval"
    assert paused_again.status == "awaiting_approval"
    assert completed.status == "completed"
    assert trace.thread_id == thread_id
    assert len(trace.trace_id) == 64
    assert [event.sequence for event in trace.events] == list(range(1, len(trace.events) + 1))

    event_types = {event.event_type for event in trace.events}
    assert {
        "node_started",
        "node_completed",
        "tool_started",
        "tool_completed",
        "destination_selected",
        "constraint_passed",
        "constraint_failed",
        "candidate_accepted",
        "candidate_rejected",
        "interrupt",
        "human_response",
        "completed",
    } <= event_types
    assert [
        event.destination
        for event in trace.events
        if event.event_type == "destination_selected"
    ] == ["Lucerne", "Lugano", "Montreux"]
    assert [
        event.destination for event in trace.events if event.event_type == "interrupt"
    ] == ["Lugano", "Montreux"]
    assert [
        event.data["response"]
        for event in trace.events
        if event.event_type == "human_response"
    ] == ["find_another", "accept"]
    assert all(event.event_type != "error" for event in trace.events)


@pytest.mark.asyncio
async def test_retry_hook_becomes_a_safe_retry_event_without_waiting() -> None:
    observer = InMemoryTripObserver()
    calls = 0

    async def flaky_operation() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("temporary weather timeout")
        return "loaded"

    async def no_wait(_: float) -> None:
        return None

    async def record_retry(attempt: RetryAttempt) -> None:
        observer.record(
            thread_id="retry-thread",
            event_type="retry",
            name="weather_api",
            data={
                "retry_number": attempt.retry_number,
                "delay_seconds": attempt.delay_seconds,
                "error_type": type(attempt.error).__name__,
            },
        )

    assert await retry_async(flaky_operation, sleep=no_wait, on_retry=record_retry) == "loaded"
    retry_event = observer.get_trace("retry-thread").events[0]
    assert retry_event.event_type == "retry"
    assert retry_event.data == {
        "retry_number": 1,
        "delay_seconds": 0.5,
        "error_type": "ReadTimeout",
    }


def test_event_data_redacts_sensitive_keys_but_keeps_token_usage() -> None:
    observer = InMemoryTripObserver()

    event = observer.record(
        thread_id="redaction-thread",
        event_type="tool_completed",
        name="weather_api",
        data={
            "api_key": "should-not-appear",
            "headers": {"Authorization": "Bearer should-not-appear"},
            "token_usage": {"input": 12, "output": 3},
        },
    )

    assert event.data["api_key"] == "[REDACTED]"
    assert event.data["headers"]["Authorization"] == "[REDACTED]"
    assert event.data["token_usage"] == {"input": 12, "output": 3}


@contextmanager
def _null_context():
    yield


class FakeRemoteObservation:
    def __init__(self, client: "FakeLangfuseClient", kwargs: dict) -> None:
        self.client = client
        self.kwargs = kwargs
        self.id = f"observation-{len(client.observations) + 1}"

    def __enter__(self):
        self.kwargs["parent_id"] = self.client.stack[-1] if self.client.stack else None
        self.client.stack.append(self.id)
        self.client.observations.append(self.kwargs)
        return self

    def __exit__(self, exc_type, exc, tb):
        del exc_type, exc, tb
        self.kwargs["ended"] = True
        self.client.stack.pop()
        return False

    def update(self, **kwargs):
        self.kwargs["update"] = kwargs
        return self


class FakeLangfuseClient:
    def __init__(self) -> None:
        self.observations: list[dict] = []
        self.events: list[dict] = []
        self.stack: list[str] = []
        self.flushes = 0

    def create_trace_id(self, *, seed: str) -> str:
        del seed
        return "a" * 32

    def start_as_current_observation(self, **kwargs):
        return FakeRemoteObservation(self, kwargs)

    def create_event(self, **kwargs):
        kwargs["parent_id"] = self.stack[-1] if self.stack else None
        self.events.append(kwargs)
        return object()

    def flush(self) -> None:
        self.flushes += 1


def test_langfuse_observer_uses_one_trace_current_context_and_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    propagated: list[dict] = []

    def fake_propagate_attributes(**kwargs):
        propagated.append(kwargs)
        return _null_context()

    monkeypatch.setattr(
        "app.observability.langfuse.propagate_attributes",
        fake_propagate_attributes,
    )
    client = FakeLangfuseClient()
    observer = LangfuseTripObserver(client, tags=["demo"], environment="demo")  # type: ignore[arg-type]

    with observer.operation(
        thread_id="langfuse-thread",
        name="trip-search",
        observation_type="agent",
    ):
        with observer.operation(
            thread_id="langfuse-thread",
            name="weather_api",
            observation_type="tool",
            input_data={"headers": {"Authorization": "Bearer secret"}},
        ) as operation:
            operation.set_output({"status": "success"})
        observer.record(
            thread_id="langfuse-thread",
            event_type="constraint_passed",
            name="temperature",
            data={"passed": True},
        )
    observer.flush()

    assert observer.get_trace("langfuse-thread").trace_id == "a" * 32
    assert client.observations[0]["trace_context"] == {"trace_id": "a" * 32}
    assert client.observations[1]["trace_context"] == {"trace_id": "a" * 32}
    assert client.observations[0]["parent_id"] is None
    assert client.observations[1]["parent_id"] == "observation-1"
    assert client.events[0]["parent_id"] == "observation-1"
    assert client.events[0]["trace_context"] == {"trace_id": "a" * 32}
    assert client.observations[1]["input"]["headers"]["Authorization"] == "[REDACTED]"
    assert "ended" not in client.events[0]
    assert client.observations[0]["ended"] is True
    assert client.flushes == 1
    assert propagated == [
        {
            "session_id": "langfuse-thread",
            "tags": ["trip-planner", "demo"],
            "metadata": {"thread_id": "langfuse-thread"},
            "trace_name": "trip-search",
            "environment": "demo",
        }
    ]


def test_create_trip_observer_stays_local_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    monkeypatch.delenv("LANGFUSE_TRACING_ENVIRONMENT", raising=False)

    assert isinstance(create_trip_observer(), InMemoryTripObserver)
    assert langfuse_is_configured() is False


def test_create_trip_observer_uses_shared_langfuse_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = object()

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_TRACING_ENVIRONMENT", "demo")
    monkeypatch.setattr("app.observability.langfuse.get_client", lambda: client)

    observer = create_trip_observer(tags=["api"])

    assert isinstance(observer, LangfuseTripObserver)
    assert observer._client is client
    assert observer._environment == "demo"
    assert observer._tags == ["trip-planner", "api"]
    assert langfuse_is_configured() is True
