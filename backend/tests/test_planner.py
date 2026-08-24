import json
from datetime import date, datetime
from types import SimpleNamespace

import pytest

from app.agent.graph import LangGraphTripAgent
from app.agent.planner import (
    DEFAULT_OPENAI_MODEL,
    DESTINATION_CHOICE_SYSTEM,
    OpenAIPlanner,
    ScriptedPlanner,
    SequentialPlanner,
    build_destination_choice_messages,
    build_recommendation_messages,
    remaining_destinations,
)
from app.models.planner import PlannerDecision, TripRecommendation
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


class RecordingPlanner:
    def __init__(self, inner: SequentialPlanner | ScriptedPlanner) -> None:
        self.inner = inner
        self.remaining_seen: list[list[str]] = []
        self.tried_seen: list[list[str]] = []
        self.candidate_destinations_seen: list[list[str]] = []

    async def choose_destination(self, request, remaining, destinations_tried, candidates):
        self.remaining_seen.append(list(remaining))
        self.tried_seen.append(list(destinations_tried))
        self.candidate_destinations_seen.append(
            [candidate.destination for candidate in candidates]
        )
        return await self.inner.choose_destination(
            request, remaining, destinations_tried, candidates
        )

    async def write_recommendation(self, request, candidate):
        return await self.inner.write_recommendation(request, candidate)


def _example_request() -> TripRequest:
    return TripRequest(date=date(2026, 8, 29), preferences=["lake", "old town"])


def _lucerne_candidate(*, accepted: bool) -> CandidateTrip:
    return CandidateTrip(
        destination="Lucerne",
        weather=WeatherResult(
            location="Lucerne",
            date=date(2026, 8, 29),
            max_temperature_c=15.0,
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
            duration_minutes=62,
            transfers=0,
            products=["IR"],
        ),
        estimated_transport_cost_chf="25.83",
        constraint_results={
            "travel_time": True,
            "temperature": False,
            "transfers": True,
            "budget": True,
        },
        accepted=accepted,
    )


def test_remaining_destinations_excludes_tried_cities() -> None:
    assert remaining_destinations(
        ["Lucerne", "Bern", "Lugano"],
        ["Lucerne"],
    ) == ["Bern", "Lugano"]


def test_destination_choice_prompt_lists_only_remaining_cities() -> None:
    request = _example_request()
    lucerne = _lucerne_candidate(accepted=False)
    messages = build_destination_choice_messages(
        request,
        remaining=["Bern", "Lugano"],
        destinations_tried=["Lucerne"],
        candidates=[lucerne],
    )

    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == DESTINATION_CHOICE_SYSTEM
    payload = json.loads(messages[1]["content"])
    assert payload["remaining_destinations"] == ["Bern", "Lugano"]
    assert payload["destinations_tried"] == ["Lucerne"]
    assert payload["previous_candidates"][0]["destination"] == "Lucerne"
    assert payload["previous_candidates"][0]["constraint_results"]["temperature"] is False
    assert "Lucerne" not in payload["remaining_destinations"]


def test_recommendation_prompt_does_not_ask_the_model_to_recheck_limits() -> None:
    messages = build_recommendation_messages(
        _example_request(),
        _lucerne_candidate(accepted=True),
    )
    assert "Do not re-check" in messages[0]["content"]
    payload = json.loads(messages[1]["content"])
    assert payload["accepted_candidate"]["accepted"] is True


@pytest.mark.asyncio
async def test_graph_second_planner_call_omits_failed_lucerne() -> None:
    recorder = RecordingPlanner(SequentialPlanner())
    agent = LangGraphTripAgent(
        FakeWeatherClient({"Lucerne": 15.0, "Lugano": 24.0}),
        FakeTransportClient({"Lucerne": 62, "Lugano": 125}),
        ("Lucerne", "Lugano"),
        planner=recorder,
    )

    result = await agent.plan(_example_request())

    assert recorder.remaining_seen == [["Lucerne", "Lugano"], ["Lugano"]]
    assert recorder.tried_seen == [[], ["Lucerne"]]
    assert recorder.candidate_destinations_seen == [[], ["Lucerne"]]
    assert result.recommended_candidate is not None
    assert result.recommended_candidate.destination == "Lugano"
    assert result.recommendation is not None


class RepeatLucernePlanner:
    """Returns Lucerne on every call so the graph guard can reject the repeat."""

    async def choose_destination(self, request, remaining, destinations_tried, candidates):
        del request, remaining, destinations_tried, candidates
        return PlannerDecision(
            action="investigate",
            destination="Lucerne",
            reason="Ignore remaining and pick Lucerne again.",
            confidence=0.5,
        )

    async def write_recommendation(self, request, candidate):
        del request, candidate
        return TripRecommendation(summary="unused", preference_fit="unused")


@pytest.mark.asyncio
async def test_graph_rejects_a_planner_that_repeats_a_tried_city() -> None:
    agent = LangGraphTripAgent(
        FakeWeatherClient({"Lucerne": 15.0, "Lugano": 24.0}),
        FakeTransportClient({"Lucerne": 62, "Lugano": 125}),
        ("Lucerne", "Lugano"),
        planner=RepeatLucernePlanner(),
    )

    with pytest.raises(ValueError, match="Planner must investigate one remaining destination"):
        await agent.plan(_example_request())


@pytest.mark.asyncio
async def test_no_match_does_not_write_a_recommendation() -> None:
    agent = LangGraphTripAgent(
        FakeWeatherClient({"Lucerne": 15.0}),
        FakeTransportClient({"Lucerne": 62}),
        ("Lucerne",),
    )

    result = await agent.plan(_example_request())

    assert result.status == "no_match"
    assert result.recommendation is None


class FakeParsedCompletion:
    def __init__(
        self,
        parsed: PlannerDecision | TripRecommendation,
        usage: object | None = None,
    ) -> None:
        self.choices = [SimpleNamespace(message=SimpleNamespace(parsed=parsed))]
        self.usage = usage


class FakeOpenAIClient:
    def __init__(self, parsed: PlannerDecision | TripRecommendation) -> None:
        self.parsed = parsed
        self.kwargs: dict | None = None
        self.usage: object | None = None
        self.beta = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(parse=self.parse))
        )

    async def parse(self, **kwargs):
        self.kwargs = kwargs
        return FakeParsedCompletion(self.parsed, usage=self.usage)


@pytest.mark.asyncio
async def test_openai_planner_sends_remaining_cities_and_pydantic_schema() -> None:
    decision = PlannerDecision(
        action="investigate",
        destination="Lucerne",
        reason="Lake city close to Zurich.",
        confidence=0.82,
    )
    client = FakeOpenAIClient(decision)
    planner = OpenAIPlanner(client=client, model="gpt-4o-mini")

    result = await planner.choose_destination(
        request=_example_request(),
        remaining=["Lucerne", "Lugano"],
        destinations_tried=[],
        candidates=[],
    )

    assert result == decision
    assert client.kwargs is not None
    assert client.kwargs["model"] == "gpt-4o-mini"
    assert client.kwargs["response_format"] is PlannerDecision
    assert client.kwargs["messages"][0]["content"] == DESTINATION_CHOICE_SYSTEM
    payload = json.loads(client.kwargs["messages"][1]["content"])
    assert payload["remaining_destinations"] == ["Lucerne", "Lugano"]


@pytest.mark.asyncio
async def test_openai_planner_recommendation_uses_recommendation_schema() -> None:
    recommendation = TripRecommendation(
        summary="Lugano fits a sunny lake day.",
        preference_fit="Lake and old town.",
    )
    client = FakeOpenAIClient(recommendation)
    planner = OpenAIPlanner(client=client)

    result = await planner.write_recommendation(
        _example_request(),
        _lucerne_candidate(accepted=True),
    )

    assert result == recommendation
    assert client.kwargs is not None
    assert client.kwargs["response_format"] is TripRecommendation


@pytest.mark.asyncio
async def test_openai_planner_keeps_only_numeric_usage_for_observability() -> None:
    decision = PlannerDecision(
        action="investigate",
        destination="Lucerne",
        reason="Close to Zurich.",
        confidence=0.82,
    )
    client = FakeOpenAIClient(decision)
    client.usage = SimpleNamespace(prompt_tokens=12, completion_tokens=7, total_tokens=19)
    planner = OpenAIPlanner(client=client)

    await planner.choose_destination(
        request=_example_request(),
        remaining=["Lucerne"],
        destinations_tried=[],
        candidates=[],
    )

    assert planner.last_usage_details == {"input": 12, "output": 7, "total": 19}


def test_openai_planner_uses_env_model_or_cheap_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeOpenAIClient(
        PlannerDecision(
            action="investigate",
            destination="Lucerne",
            reason="Next city.",
            confidence=1.0,
        )
    )
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    assert OpenAIPlanner(client=client).model_name == DEFAULT_OPENAI_MODEL

    monkeypatch.setenv("OPENAI_MODEL", "gpt-5-nano")
    assert OpenAIPlanner(client=client).model_name == "gpt-5-nano"
