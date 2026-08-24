"""Record safe execution events locally. Langfuse mirroring lives in langfuse.py."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from time import perf_counter
from typing import Any, ContextManager, Literal, Protocol

from app.models.execution import (
    ExecutionEvent,
    ExecutionEventType,
    ExecutionTrace,
    safe_error_details,
    sanitize_for_observability,
)

ObservationType = Literal["agent", "node", "tool", "generation"]

_STARTED_EVENT: dict[ObservationType, ExecutionEventType] = {
    "agent": "agent_started",
    "node": "node_started",
    "tool": "tool_started",
    "generation": "generation_started",
}
_COMPLETED_EVENT: dict[ObservationType, ExecutionEventType] = {
    "agent": "agent_completed",
    "node": "node_completed",
    "tool": "tool_completed",
    "generation": "generation_completed",
}


class OperationScope:
    """Mutable, safe output collected while an observed operation runs."""

    def __init__(
        self,
        *,
        thread_id: str,
        name: str,
        observation_type: ObservationType,
        destination: str | None,
        input_data: dict[str, Any] | None,
        model: str | None,
    ) -> None:
        self.thread_id = thread_id
        self.name = name
        self.observation_type = observation_type
        self.destination = destination
        self.input_data = input_data or {}
        self.model = model
        self.output_data: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        self.usage_details: dict[str, int] | None = None
        self.cost_details: dict[str, float] | None = None
        self.remote_observation: Any | None = None
        self.remote_context: Any | None = None
        self.remote_attributes: Any | None = None

    def set_output(self, output_data: dict[str, Any]) -> None:
        self.output_data = output_data

    def add_metadata(self, **metadata: Any) -> None:
        self.metadata.update(metadata)

    def set_usage_details(self, usage_details: dict[str, int]) -> None:
        """Attach provider-reported token counts to an LLM generation."""

        self.usage_details = usage_details

    def set_cost_details(self, cost_details: dict[str, float]) -> None:
        """Attach an explicit cost when a provider supplied one."""

        self.cost_details = cost_details


class TripObserver(Protocol):
    """Small seam between the graph and an observability provider."""

    def operation(
        self,
        *,
        thread_id: str,
        name: str,
        observation_type: ObservationType,
        destination: str | None = None,
        input_data: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> ContextManager[OperationScope]: ...

    def record(
        self,
        *,
        thread_id: str,
        event_type: ExecutionEventType,
        name: str,
        destination: str | None = None,
        data: dict[str, Any] | None = None,
        latency_ms: float | None = None,
    ) -> ExecutionEvent: ...

    def get_trace(self, thread_id: str) -> ExecutionTrace: ...

    def flush(self) -> None: ...


class InMemoryTripObserver:
    """Credential-free observer used by tests, demos, and local development."""

    def __init__(self) -> None:
        self._events_by_thread: dict[str, list[ExecutionEvent]] = {}

    @contextmanager
    def operation(
        self,
        *,
        thread_id: str,
        name: str,
        observation_type: ObservationType,
        destination: str | None = None,
        input_data: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Iterator[OperationScope]:
        """Measure an operation and emit its start, completion, or error events."""

        scope = OperationScope(
            thread_id=thread_id,
            name=name,
            observation_type=observation_type,
            destination=destination,
            input_data=input_data,
            model=model,
        )
        self._on_operation_started(scope)
        self.record(
            thread_id=thread_id,
            event_type=_STARTED_EVENT[observation_type],
            name=name,
            destination=destination,
            data={"input": input_data or {}, "model": model},
        )
        started_at = perf_counter()

        try:
            yield scope
        except Exception as error:
            latency_ms = round((perf_counter() - started_at) * 1000, 2)
            if type(error).__name__ == "GraphInterrupt":
                # LangGraph uses this internal exception to unwind a node when
                # ``interrupt()`` pauses.  It is expected control flow, not an
                # application error.  The agent records the real pause once it
                # receives the interrupted result.
                self._on_operation_finished(scope, latency_ms=latency_ms, error=None)
                raise
            details = safe_error_details(error)
            self.record(
                thread_id=thread_id,
                event_type="error",
                name=name,
                destination=destination,
                data=details,
                latency_ms=latency_ms,
            )
            self._on_operation_finished(scope, latency_ms=latency_ms, error=error)
            raise
        else:
            latency_ms = round((perf_counter() - started_at) * 1000, 2)
            completion_data = {
                "output": scope.output_data,
                "model": model,
                "usage_details": scope.usage_details,
                "cost_details": scope.cost_details,
                **scope.metadata,
            }
            self.record(
                thread_id=thread_id,
                event_type=_COMPLETED_EVENT[observation_type],
                name=name,
                destination=destination,
                data=completion_data,
                latency_ms=latency_ms,
            )
            self._on_operation_finished(scope, latency_ms=latency_ms, error=None)

    def record(
        self,
        *,
        thread_id: str,
        event_type: ExecutionEventType,
        name: str,
        destination: str | None = None,
        data: dict[str, Any] | None = None,
        latency_ms: float | None = None,
    ) -> ExecutionEvent:
        """Append one discrete safe event to the thread's local trace."""

        events = self._events_by_thread.setdefault(thread_id, [])
        event = ExecutionEvent(
            sequence=len(events) + 1,
            thread_id=thread_id,
            event_type=event_type,
            name=name,
            destination=destination,
            data=data or {},
            latency_ms=latency_ms,
        )
        events.append(event)
        self._on_event(event)
        return event

    def get_trace(self, thread_id: str) -> ExecutionTrace:
        """Return the local, typed timeline for one workflow thread."""

        return ExecutionTrace(
            trace_id=deterministic_trace_id(thread_id),
            thread_id=thread_id,
            events=list(self._events_by_thread.get(thread_id, [])),
        )

    def flush(self) -> None:
        """The in-memory observer has nothing buffered outside this process."""

    def _on_operation_started(self, scope: OperationScope) -> None:
        del scope

    def _on_operation_finished(
        self,
        scope: OperationScope,
        *,
        latency_ms: float,
        error: Exception | None,
    ) -> None:
        del scope, latency_ms, error

    def _on_event(self, event: ExecutionEvent) -> None:
        del event


def deterministic_trace_id(thread_id: str) -> str:
    """Build a valid, repeatable W3C trace ID without exposing the thread value."""

    return sha256(thread_id.encode("utf-8")).hexdigest()
