"""Safe, typed records for one observable trip-planning execution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, JsonValue, field_validator

ExecutionEventType = Literal[
    "agent_started",
    "agent_completed",
    "node_started",
    "node_completed",
    "tool_started",
    "tool_completed",
    "generation_started",
    "generation_completed",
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
]

_SENSITIVE_KEY_PARTS = ("api_key", "authorization", "secret", "password", "credential")
_SENSITIVE_EXACT_KEYS = {"token", "access_token", "refresh_token"}


def sanitize_for_observability(value: Any) -> JsonValue:
    """Convert values to JSON-safe data and redact values that look secret.

    Observability is useful only if it is safe to send to a third-party service.
    This function deliberately accepts typed application data, not raw HTTP request
    or response objects.  Unknown objects are represented by their type name.
    """

    if isinstance(value, BaseModel):
        return sanitize_for_observability(value.model_dump(mode="json"))
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Mapping):
        sanitized: dict[str, JsonValue] = {}
        for key, item in value.items():
            key_text = str(key)
            normalized_key = key_text.lower().replace("-", "_")
            if (
                normalized_key in _SENSITIVE_EXACT_KEYS
                or any(part in normalized_key for part in _SENSITIVE_KEY_PARTS)
            ):
                sanitized[key_text] = "[REDACTED]"
            else:
                sanitized[key_text] = sanitize_for_observability(item)
        return sanitized
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [sanitize_for_observability(item) for item in value]
    return {"unserializable_type": type(value).__name__}


def safe_error_details(error: Exception) -> dict[str, JsonValue]:
    """Describe a failure without preserving its potentially sensitive message."""

    status_code = getattr(error, "status_code", None)
    if status_code is None:
        status_code = getattr(getattr(error, "response", None), "status_code", None)

    details: dict[str, JsonValue] = {"error_type": type(error).__name__}
    if isinstance(status_code, int):
        details["status_code"] = status_code
    return details


class ExecutionEvent(BaseModel):
    """One safe activity record in a single trip-planning trace."""

    event_id: str = Field(default_factory=lambda: str(uuid4()))
    sequence: int
    occurred_at: datetime = Field(default_factory=datetime.now)
    thread_id: str
    event_type: ExecutionEventType
    name: str
    destination: str | None = None
    data: dict[str, JsonValue] = Field(default_factory=dict)
    latency_ms: float | None = None

    @field_validator("data", mode="before")
    @classmethod
    def data_must_be_safe_json(cls, value: Any) -> dict[str, JsonValue]:
        sanitized = sanitize_for_observability(value or {})
        if not isinstance(sanitized, dict):
            raise ValueError("execution event data must be a JSON object")
        return sanitized


class ExecutionTrace(BaseModel):
    """The inspectable, local representation of one Langfuse trace."""

    trace_id: str
    thread_id: str
    events: list[ExecutionEvent] = Field(default_factory=list)

