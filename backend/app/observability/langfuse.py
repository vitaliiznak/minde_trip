"""Optional Langfuse forwarding for the same safe trip events."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from langfuse import Langfuse, get_client, propagate_attributes
from pydantic import JsonValue

from app.models.execution import (
    ExecutionEvent,
    ExecutionTrace,
    safe_error_details,
    sanitize_for_observability,
)
from app.observability.trip import (
    InMemoryTripObserver,
    ObservationType,
    OperationScope,
    TripObserver,
)

_LANGFUSE_TYPES: dict[ObservationType, str] = {
    "agent": "agent",
    "node": "span",
    "tool": "tool",
    "generation": "generation",
}
_REMOTE_DISCRETE_EVENTS = {
    "destination_selected",
    "retry",
    "constraint_passed",
    "constraint_failed",
    "candidate_accepted",
    "candidate_rejected",
    "interrupt",
    "human_response",
    "error",
    "completed",
}
_DEFAULT_TAG = "trip-planner"
_DEFAULT_ENVIRONMENT = "local"


class LangfuseTripObserver(InMemoryTripObserver):
    """Mirror the local timeline onto one Langfuse trace per ``thread_id``."""

    def __init__(
        self,
        client: Langfuse,
        *,
        tags: Sequence[str] | None = None,
        environment: str | None = None,
    ) -> None:
        super().__init__()
        self._client = client
        self._tags = _unique_tags(tags)
        self._environment = environment or os.getenv("LANGFUSE_TRACING_ENVIRONMENT") or _DEFAULT_ENVIRONMENT
        self._remote_trace_ids: dict[str, str] = {}

    def get_trace(self, thread_id: str) -> ExecutionTrace:
        """Expose the same Langfuse trace ID the dashboard will show."""

        trace = super().get_trace(thread_id)
        return trace.model_copy(update={"trace_id": self._remote_trace_id(thread_id)})

    def flush(self) -> None:
        """Ask the shared Langfuse client to send queued observations."""

        self._run_safely(self._client.flush)

    def _on_operation_started(self, scope: OperationScope) -> None:
        context = self._run_safely(
            lambda: self._client.start_as_current_observation(
                trace_context=self._trace_context(scope.thread_id),
                name=scope.name,
                as_type=_LANGFUSE_TYPES[scope.observation_type],  # type: ignore[arg-type]
                input=sanitize_for_observability(scope.input_data),
                metadata=sanitize_for_observability(
                    {
                        "thread_id": scope.thread_id,
                        "destination": scope.destination,
                        "observation_type": scope.observation_type,
                    }
                ),
                model=scope.model,
            )
        )
        if context is None:
            return
        observation = self._run_safely(context.__enter__)
        if observation is None:
            self._run_safely(lambda: context.__exit__(None, None, None))
            return
        scope.remote_context = context
        scope.remote_observation = observation
        if scope.observation_type != "agent":
            return
        attributes = self._run_safely(
            lambda: propagate_attributes(
                session_id=scope.thread_id,
                tags=self._tags,
                metadata={"thread_id": scope.thread_id},
                trace_name="trip-search",
                environment=self._environment,
            )
        )
        if attributes is None:
            return
        self._run_safely(attributes.__enter__)
        scope.remote_attributes = attributes

    def _on_operation_finished(
        self,
        scope: OperationScope,
        *,
        latency_ms: float,
        error: Exception | None,
    ) -> None:
        observation = scope.remote_observation
        if observation is not None:
            metadata: dict[str, JsonValue] = {
                "latency_ms": latency_ms,
                **sanitize_for_observability(scope.metadata),  # type: ignore[arg-type]
            }
            output: JsonValue = sanitize_for_observability(scope.output_data)
            if error is not None:
                metadata["error"] = safe_error_details(error)
                output = {"error": safe_error_details(error)}
            self._run_safely(
                lambda: observation.update(
                    output=output,
                    metadata=metadata,
                    level="ERROR" if error is not None else "DEFAULT",
                    status_message=type(error).__name__ if error is not None else None,
                    usage_details=scope.usage_details,
                    cost_details=scope.cost_details,
                )
            )
        if scope.remote_attributes is not None:
            self._run_safely(lambda: scope.remote_attributes.__exit__(None, None, None))
        if scope.remote_context is not None:
            self._run_safely(lambda: scope.remote_context.__exit__(None, None, None))

    def _on_event(self, event: ExecutionEvent) -> None:
        if event.event_type not in _REMOTE_DISCRETE_EVENTS:
            return

        # create_event is point-in-time and parents itself from the current
        # OpenTelemetry span.  Do not call end() on the returned event.
        self._run_safely(
            lambda: self._client.create_event(
                trace_context=self._trace_context(event.thread_id),
                name=f"{event.event_type}:{event.name}",
                input=event.data,
                metadata={
                    "thread_id": event.thread_id,
                    "destination": event.destination,
                    "latency_ms": event.latency_ms,
                    "sequence": event.sequence,
                },
                level="ERROR" if event.event_type == "error" else "DEFAULT",
            )
        )

    def _remote_trace_id(self, thread_id: str) -> str:
        if thread_id not in self._remote_trace_ids:
            self._remote_trace_ids[thread_id] = self._client.create_trace_id(seed=thread_id)
        return self._remote_trace_ids[thread_id]

    def _trace_context(self, thread_id: str) -> dict[str, str]:
        """Keep pause and resume on one trace; nesting comes from OTEL context."""

        return {"trace_id": self._remote_trace_id(thread_id)}

    @staticmethod
    def _run_safely(operation: Any) -> Any | None:
        """Observability failure must never change a trip-planning decision."""

        try:
            return operation()
        except Exception:
            return None


def langfuse_is_configured() -> bool:
    """True only when both Langfuse credentials are deliberately set."""

    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def create_trip_observer(*, tags: Sequence[str] | None = None) -> TripObserver:
    """Use the shared Langfuse client only when credentials are configured."""

    if not langfuse_is_configured():
        return InMemoryTripObserver()
    return LangfuseTripObserver(get_client(), tags=tags)


def flush_langfuse() -> None:
    """Flush the process-wide client. Safe to call when Langfuse is unused."""

    if not langfuse_is_configured():
        return
    try:
        get_client().flush()
    except Exception:
        return


def _unique_tags(tags: Sequence[str] | None) -> list[str]:
    resolved: list[str] = []
    for tag in (_DEFAULT_TAG, *(tags or ())):
        if tag and tag not in resolved:
            resolved.append(tag)
    return resolved
