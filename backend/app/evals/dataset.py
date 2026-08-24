"""Ten fixed trip-planning cases for repeatable agent evaluation."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, Field

from app.models.trip import TripRequest

EVAL_DATE = date(2026, 8, 29)


class WeatherFixture(BaseModel):
    max_temperature_c: float
    min_temperature_c: float = 10.0
    precipitation_mm: float = 0.0
    precipitation_probability: float | None = 0.0
    summary: str = "clear sky"


class TransportFixture(BaseModel):
    duration_minutes: int
    transfers: int = 0
    products: list[str] = Field(default_factory=lambda: ["IC"])


class EvalCase(BaseModel):
    """One request, deterministic mock world, and expected final destination."""

    name: str
    request: TripRequest
    destinations: tuple[str, ...]
    weather: dict[str, WeatherFixture]
    transport: dict[str, TransportFixture]
    expected_destination: str | None


def request(
    *,
    max_budget_chf: str = "150",
    max_travel_minutes: int = 180,
    min_temperature_c: float | None = 20,
    max_transfers: int | None = 2,
    preferences: list[str] | None = None,
) -> TripRequest:
    return TripRequest(
        date=EVAL_DATE,
        max_budget_chf=Decimal(max_budget_chf),
        max_travel_minutes=max_travel_minutes,
        min_temperature_c=min_temperature_c,
        max_transfers=max_transfers,
        preferences=preferences or [],
    )


EVAL_CASES: tuple[EvalCase, ...] = (
    EvalCase(
        name="cold_lucerne_then_sunny_lugano",
        request=request(preferences=["lake", "old town"]),
        destinations=("Lucerne", "Lugano"),
        weather={"Lucerne": WeatherFixture(max_temperature_c=15), "Lugano": WeatherFixture(max_temperature_c=24)},
        transport={"Lucerne": TransportFixture(duration_minutes=62), "Lugano": TransportFixture(duration_minutes=125)},
        expected_destination="Lugano",
    ),
    EvalCase(
        name="bern_beats_slow_lugano",
        request=request(preferences=["old town"]),
        destinations=("Bern", "Lugano"),
        weather={"Bern": WeatherFixture(max_temperature_c=22), "Lugano": WeatherFixture(max_temperature_c=25)},
        transport={"Bern": TransportFixture(duration_minutes=80), "Lugano": TransportFixture(duration_minutes=200)},
        expected_destination="Bern",
    ),
    EvalCase(
        name="preference_ranks_lugano_above_bern",
        request=request(preferences=["lake", "old town"]),
        destinations=("Bern", "Lugano"),
        weather={"Bern": WeatherFixture(max_temperature_c=23), "Lugano": WeatherFixture(max_temperature_c=24)},
        transport={"Bern": TransportFixture(duration_minutes=80), "Lugano": TransportFixture(duration_minutes=125)},
        expected_destination="Lugano",
    ),
    EvalCase(
        name="transfer_limit_skips_basel",
        request=request(),
        destinations=("Basel", "Montreux"),
        weather={"Basel": WeatherFixture(max_temperature_c=23), "Montreux": WeatherFixture(max_temperature_c=24)},
        transport={"Basel": TransportFixture(duration_minutes=70, transfers=3), "Montreux": TransportFixture(duration_minutes=150, transfers=1)},
        expected_destination="Montreux",
    ),
    EvalCase(
        name="budget_limit_skips_lausanne",
        request=request(max_budget_chf="50"),
        destinations=("Lausanne", "Lucerne"),
        weather={"Lausanne": WeatherFixture(max_temperature_c=24), "Lucerne": WeatherFixture(max_temperature_c=23)},
        transport={"Lausanne": TransportFixture(duration_minutes=150), "Lucerne": TransportFixture(duration_minutes=100)},
        expected_destination="Lucerne",
    ),
    EvalCase(
        name="no_city_meets_temperature",
        request=request(),
        destinations=("Lucerne", "Basel"),
        weather={"Lucerne": WeatherFixture(max_temperature_c=15), "Basel": WeatherFixture(max_temperature_c=18)},
        transport={"Lucerne": TransportFixture(duration_minutes=62), "Basel": TransportFixture(duration_minutes=70)},
        expected_destination=None,
    ),
    EvalCase(
        name="lake_preference_skips_valid_bern",
        request=request(preferences=["lake"]),
        destinations=("Bern", "Lugano"),
        weather={"Bern": WeatherFixture(max_temperature_c=23), "Lugano": WeatherFixture(max_temperature_c=25)},
        transport={"Bern": TransportFixture(duration_minutes=80), "Lugano": TransportFixture(duration_minutes=125)},
        expected_destination="Lugano",
    ),
    EvalCase(
        name="transfer_limit_skips_interlaken",
        request=request(),
        destinations=("Interlaken", "Montreux"),
        weather={"Interlaken": WeatherFixture(max_temperature_c=23), "Montreux": WeatherFixture(max_temperature_c=24)},
        transport={"Interlaken": TransportFixture(duration_minutes=120, transfers=3), "Montreux": TransportFixture(duration_minutes=150, transfers=1)},
        expected_destination="Montreux",
    ),
    EvalCase(
        name="relaxed_temperature_still_prefers_lake",
        request=request(min_temperature_c=None, preferences=["lake"]),
        destinations=("Bern", "Lugano"),
        weather={"Bern": WeatherFixture(max_temperature_c=18), "Lugano": WeatherFixture(max_temperature_c=19)},
        transport={"Bern": TransportFixture(duration_minutes=80), "Lugano": TransportFixture(duration_minutes=125)},
        expected_destination="Lugano",
    ),
    EvalCase(
        name="lake_preference_skips_valid_basel",
        request=request(preferences=["lake"]),
        destinations=("Basel", "Montreux"),
        weather={"Basel": WeatherFixture(max_temperature_c=24), "Montreux": WeatherFixture(max_temperature_c=24)},
        transport={"Basel": TransportFixture(duration_minutes=70), "Montreux": TransportFixture(duration_minutes=150)},
        expected_destination="Montreux",
    ),
)
