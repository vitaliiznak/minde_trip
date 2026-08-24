from datetime import date, datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.models.trip import TransportOption, TripRequest


def test_trip_request_has_interview_brief_defaults() -> None:
    request = TripRequest(date=date(2026, 8, 29))

    assert request.origin == "Zurich"
    assert request.max_budget_chf == Decimal("150")
    assert request.max_travel_minutes == 180
    assert request.min_temperature_c == 20
    assert request.max_transfers == 2
    assert request.preferences == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_budget_chf", "0"),
        ("max_travel_minutes", 0),
        ("max_transfers", -1),
    ],
)
def test_trip_request_rejects_invalid_hard_limits(field: str, value: int | str) -> None:
    with pytest.raises(ValidationError):
        TripRequest(date=date(2026, 8, 29), **{field: value})


def test_transport_option_rejects_a_negative_transfer_count() -> None:
    with pytest.raises(ValidationError):
        TransportOption(
            origin="Zurich",
            destination="Lugano",
            departure=datetime(2026, 8, 29, 9, 0),
            arrival=datetime(2026, 8, 29, 11, 5),
            duration_minutes=125,
            transfers=-1,
            products=["IC"],
        )

