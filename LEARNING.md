# Weekend Trip Agent — learning notes

This document grows one phase at a time.  It records the engineering ideas the
project is meant to make concrete, rather than trying to document later work in
advance.

## Phase 1 — typed inputs and real API adapters

### What we built

Phase 1 has three Pydantic models:

- `TripRequest` is the user's objective and hard limits.  It rejects impossible
  inputs such as a zero budget or negative number of transfers.
- `WeatherResult` is one normalized daily forecast from Open-Meteo.
- `TransportOption` is one normalized daytime journey from the Swiss Transport
  API.

The Open-Meteo client deliberately performs two provider calls:

```text
"Lugano" → geocoding API → latitude/longitude → forecast API → WeatherResult
```

The Swiss Transport client asks for the first journey leaving around 09:00 and
translates the provider's connection JSON into a `TransportOption`:

```text
Zurich + Lugano + date → connections API → TransportOption
```

### Why an adapter exists

An external API chooses its own JSON field names, nesting, and formats.  For
example, Swiss Transport represents a journey duration as `00d02:05:00`, while
the application needs an integer number of minutes.  The adapter solves that
mismatch once at the boundary.  Code in later phases therefore receives a
stable, typed value such as `duration_minutes=125`, independent of the API's
raw format.

The injected `httpx.AsyncClient` is intentional.  Production/demo code can own
and close one real client; a test can inject `httpx.MockTransport` and exercise
the exact parsing code without depending on a live timetable or forecast.

### Deterministic Python versus LLM reasoning

Everything in Phase 1 is deterministic Python:

- construct HTTP request parameters;
- parse JSON;
- validate data with Pydantic;
- translate an Open-Meteo WMO weather code to a display label;
- convert an API duration to minutes.

There is no LLM and no agent yet.  Choosing between destinations is subjective
planning and will come later.  Checking a limit such as `duration <= 180` is
also deliberately postponed: that will remain ordinary Python, not an LLM
decision.

### What can fail

The APIs can time out, reject a request, return no city/connections, or change
their response shape.  Phase 1 makes missing city and malformed response data
clear errors.  It lets HTTP errors surface naturally.  Phase 4 will add a
reusable retry policy for temporary technical failures; a bad destination will
never be treated as a retry.

### Interview explanation

“I put each external integration behind a small typed adapter.  It maps
provider-specific JSON to validated application models, so the agent logic
doesn't need to know API formats.  The HTTP client is injected, which makes
real demos and deterministic tests use the same parsing path.  At this point
there is no AI decision-making: API integration and validation are predictable
application code.”

## Phase 2 — a framework-free agent loop

### What we built

`SimpleTripAgent` is an asynchronous Python loop over the controlled
destination list.  For each destination, it starts the weather and transport
requests together with `asyncio.gather`, joins their typed results into a
`CandidateTrip`, then applies four hard constraints:

- maximum travel time;
- minimum temperature (if set);
- maximum transfers (if set);
- maximum synthetic transport-cost estimate.

The estimate is intentionally labelled as an *estimated transport cost*.  It
is a repeatable formula (`CHF 25/hour`) for learning the budget check and must
never be presented as an SBB fare.

```text
choose next controlled destination
            |
            v
 weather API + transport API (concurrently)
            |
            v
  typed CandidateTrip + deterministic constraints
            |
    +-------+-------+
    | all pass?      |
   yes             no
    |                |
recommend     choose next destination
```

### Why this is an agent loop

The agent makes an action (investigate a destination), observes real tool
results, evaluates those results, and changes its next action when a candidate
fails.  Lucerne failing the temperature rule and the loop then trying Lugano
is the central behaviour.  It is not a retry: a retry repeats a technical
operation after a temporary failure; this loop deliberately changes the travel
candidate after a valid but unsuitable result.

For this learning phase, destination selection is a fixed order.  That makes
the test and demo deterministic.  A later LLM planner can choose among the
same controlled destinations and describe the recommendation.  It must not
own the constraint checks: the values in `constraint_results` always come from
ordinary Python.

### Interview explanation

“I started with a framework-free agent loop so its control flow is obvious.
Each iteration concurrently collects independent evidence, converts it to
typed application data, and deterministically evaluates the non-negotiable
rules.  A rejected candidate advances the planning loop; it does not retry the
same HTTP call.  The selection policy is deliberately replaceable: it is fixed
for reproducible Phase 2 tests and can later become an LLM decision, while
constraint enforcement remains Python.”

Never refactor working educational code into something more abstract unless you first explain why the refactor improves understanding.
