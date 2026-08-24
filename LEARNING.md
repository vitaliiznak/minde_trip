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

## Phase 3 — the same loop as a LangGraph state machine

### What changed

The application now also has `LangGraphTripAgent`.  It returns the same public
`TripPlanResult` as the Phase 2 agent, and it deliberately reuses the same
destination list, concurrent tool calls, cost estimator, and constraint
function.  The behaviour did not become smarter; its control flow became
explicit.

```text
START → initialize → choose_destination → gather_data → check_constraints
                                                       |
                         +-----------------------------+-------------------+
                         | accepted                     | rejected
                         v                              v
                   recommend → END        more destinations? → choose_destination
                                                   |
                                                   no
                                                   v
                                              no_match → END
```

`TripState` is the data shared by all nodes.  It holds the request, controlled
destinations, destinations already tried, current weather/transport results,
all candidates, and final status.  Each node returns only updates to this
state.  The conditional edge after `check_constraints` decides whether to
recommend, loop, or finish without a match.

### What LangGraph adds

The Phase 2 local variables and `for` loop already worked.  LangGraph makes
their state-machine shape named, inspectable, and extendable.  This will let
later phases add a step limit, safe execution events, checkpoints,
human-in-the-loop interruption, and observability at node boundaries.  It does
not replace deterministic Python or make an LLM call by itself.

### Interview explanation

“I first implemented the loop with normal Python to prove the behaviour.  I
then moved the same data into a typed LangGraph state and split the flow into
small nodes.  A conditional edge routes a rejected candidate back to
`choose_destination`, making the planning loop explicit.  LangGraph is an
orchestrator: the APIs and hard-constraint logic remain ordinary asynchronous
Python, while the graph gives me observable state transitions and a clean path
to persistence and human approval.”

## Phase 3.5 — where the LLM actually participates

Phase 3 still had no LLM.  `choose_destination` was `next()` over a fixed list.
Phase 3.5 replaces only that policy.  The graph, tools, and constraint function
stay the same.

There are two OpenAI calls, both with Pydantic structured output:

1. `choose_destination` → `PlannerDecision`  
   Subjective: which remaining controlled city is worth investigating next,
   given preferences and previous failures.
2. `recommend` → `TripRecommendation`  
   Subjective: user-facing prose for a candidate Python has already accepted.

There is no LLM for request construction, weather, transport, or hard
constraints.  `TripRequest` is built in Python and validated by Pydantic.  The
demo's example sentence maps onto model defaults (`Zurich`, `CHF 150`,
`180` minutes, `20°C`, `2` transfers) plus `preferences=["lake", "old town"]`.

```text
START → initialize → choose_destination (LLM #1)
                         → gather_data (APIs)
                         → check_constraints (Python)
                              |
              +---------------+----------------+
              | accepted                       | rejected
              v                                v
        recommend (LLM final)     remaining cities?
              → END                    /          \
                                     yes          no
                                      v            v
                              choose_destination   no_match → END
                                  (LLM #2)
```

The second planner call is necessary only when the first candidate fails a
hard constraint and another city remains.  The recommendation call is useful
for preference-fit prose and unnecessary for routing: `route_after_constraints`
already decided `recommend` from `accepted=True`.

Lucerne is not chosen again because remaining destinations are computed in
Python, those are the only cities put in the prompt, and the node rejects any
`PlannerDecision` whose destination is not in that remaining list.

`SequentialPlanner` remains the default, so Phase 3 tests stay deterministic
without an API key.  `OpenAIPlanner` is the real integration.

### Interview explanation

“The LLM does the subjective work: which remaining city to try next, and how
to describe an accepted trip.  Structured output gives me a typed
`PlannerDecision` instead of free text.  I still do not let the model judge
travel time, temperature, transfers, or budget.  Those are comparisons on
API results.  After Lucerne fails temperature, the next prompt only contains
the remaining cities, and Python refuses a repeat.  That is the agent loop:
the model proposes an investigation, tools observe, Python evaluates, the
graph routes.”

## Phase 4 — retries, timeouts, and bounded planning

### What we built

`retry_async` is one reusable policy for external technical calls.  Each call
has a 15-second timeout and, after a transient failure, retries at most three
times with 0.5, 1.0, and 2.0-second backoff.  It handles network and timeout
errors, HTTP 429, HTTP 500–599, and the equivalent temporary OpenAI SDK
errors.  The injected OpenAI client disables its own default retry so this is
the one visible policy.

Both independent tool calls in `gather_data` use this wrapper, and so do the
two OpenAI planner calls.  The calls remain concurrent; each branch manages
its own temporary failures.

```text
weather request → timeout → wait 0.5s → retry → success

Lucerne weather is 15°C → candidate rejected → investigate another city
```

The first flow is a retry.  The second is an agent-loop iteration.

The graph now has two explicit bounds:

- `MAX_DESTINATIONS = 5`: after five investigated destinations, a rejected
  fifth candidate routes to `no_match` rather than a sixth investigation.
- `MAX_GRAPH_STEPS = 20`: the LangGraph invocation has a hard execution
  ceiling.  The current maximum path has 17 named-node executions, so it ends
  normally within that ceiling.

`TripState.graph_steps` records the current named-node count for safe
inspection.  Limits and retries remain Python/graph policy, never LLM output.

### Interview explanation

“I separate a technical retry from an agent decision.  A timeout, connection
failure, 429, or 5xx may be retried with bounded exponential backoff.  A valid
but unsuitable destination must not be retried; it advances the graph to a
different candidate.  I also bound both candidate exploration and graph
execution so a bad planner, an expanded destination list, or a future routing
mistake cannot create an unbounded run.”

## Phase 5 — checkpoints and human approval

### What we built

The graph now compiles with `InMemorySaver`, and every run receives a
`thread_id`.  A candidate that passes Python's hard constraints reaches the
`recommend` node, then enters `human_review` and calls LangGraph's
`interrupt(...)` function.  The graph pauses with `status="awaiting_approval"`
and its state is saved under that thread ID.

```text
recommend → human_review → interrupt()
                             |
                        checkpoint saved
                             |
                        wait for user
                             |
            Command(resume="accept" | "find_another")
```

Resuming with `accept` records `user_approved=True`, routes to `complete`, and
ends with `status="completed"`.  Resuming with `find_another` records
`user_approved=False` on the otherwise valid candidate, then returns through
the graph loop to choose another destination.  Hard acceptance and user
approval are intentionally different facts.

`interrupt()` restarts the interrupted node when it resumes.  Therefore the
code before the interrupt constructs only a response payload; it makes no
external API calls or other side effects that could be duplicated.

### Interview explanation

“I use a LangGraph checkpointer and a stable thread ID to turn a graph run into
a resumable workflow.  The graph pauses after producing a valid recommendation
and exposes only a safe approval payload.  `Command(resume=...)` continues the
same checkpointed thread.  Accepting completes the run; rejecting by the user
marks that candidate separately from hard-constraint acceptance and loops to a
new destination.  I keep the interrupt node side-effect free before the pause
because LangGraph re-executes it on resume.”

## Phase 6 — safe execution traces and Langfuse observability

### What we built

Every `LangGraphTripAgent` now receives a `TripObserver`.  Its default is the
credential-free `InMemoryTripObserver`, which keeps typed `ExecutionEvent`
objects for tests and demos.  If both `LANGFUSE_PUBLIC_KEY` and
`LANGFUSE_SECRET_KEY` are set, `create_trip_observer()` instead creates a
`LangfuseTripObserver` around the process-wide `get_client()` singleton.
SDK details live in `app/observability/langfuse.py`.  The observer keeps the
same local trace and mirrors its safe operations and events to Langfuse.

The thread ID produces one deterministic Langfuse trace ID and is also the
Langfuse `session_id`.  Nested spans use `start_as_current_observation` so
OpenTelemetry, not a hand-rolled parent id, owns the tree.  A paused start and
later `Command(resume=...)` are separate Python invocations, but their agent,
node, tool, and human-review records all belong to that one trace and session.
A Langfuse failure is deliberately ignored by the observer: observing a trip
must never change the trip decision.

```text
trip-search / phase-6-demo (one trace ID)
|
├─ agent: trip-search
|  ├─ span: initialize
|  ├─ span: choose_destination
|  ├─ span: gather_data
|  |  ├─ tool: weather_api
|  |  └─ tool: transport_api
|  ├─ span: check_constraints
|  └─ span: human_review → interrupt
|
├─ agent: trip-search-resume (same trace ID)
|  └─ ... choose another destination ...
|
└─ agent: trip-search-resume (same trace ID)
   └─ complete
```

`operation(...)` measures a node, tool, agent, or real LLM generation.  A
finished operation emits matching `*_started` and `*_completed` events with
latency.  A paused `human_review` emits its start and an `interrupt` event;
it deliberately has no false completion while LangGraph is waiting.  The graph
also emits discrete decision events: destination selected, retry, each
constraint result, candidate accepted/rejected, interrupt, human response,
error, and final completion.  This gives a frontend or a debugging session a
safe activity timeline without making it part of `TripState`.

Weather and transport are separate `tool` observations even though
`asyncio.gather` starts them together.  The retry callback records only the
retry number, delay, and exception class—not the raw exception message or HTTP
request.  Tool results are Pydantic data converted to JSON, never raw HTTP
objects.

When the `OpenAIPlanner` is used, the graph records the actual safe prompt
messages, structured output, configured model, and provider-reported
input/output/total token counts as a `generation`.  Langfuse can estimate cost
from that model and usage.  `SequentialPlanner` and `ScriptedPlanner` are not
LLMs, so they correctly produce no generation observation.

`sanitize_for_observability()` recursively redacts API-key, authorization,
secret, password, credential, and access-token fields before any event is
stored or forwarded.  It intentionally preserves fields such as `token_usage`.
The observer only accepts application models and small dictionaries; unknown
objects become a type name rather than a potentially sensitive string.

`uv run python scripts/demo_phase_6.py` is the offline, scripted walkthrough.
`uv run python scripts/demo_phase_6.py --live` switches only the planner to
`OpenAIPlanner`; it requires `OPENAI_API_KEY` and creates real `generation`
observations.  Adding the three Langfuse environment values mirrors that same
full pause/resume run to the dashboard.

### Trace, span, generation, and event

- A **trace** is the complete trip workflow for one `thread_id`, including
  pauses and resumes.
- A **span** is one timed non-LLM operation inside it, such as
  `check_constraints` or `gather_data`.
- A **tool observation** is one timed external action, such as `weather_api`.
- A **generation** is one real model invocation, including its model, safe
  input/output, token usage, and cost information.
- An **event** is a point-in-time fact: `constraint_failed`, `retry`, or
  `human_response`.

### Interview explanation

“I made observability a typed application concern rather than scattered print
statements.  The graph emits a safe local event trace at each meaningful
boundary, and the same data is optionally forwarded to Langfuse.  One thread
maps to one trace even when human approval pauses and resumes the workflow.
Spans measure nodes and tools; generations exist only for real LLM calls and
include model and token usage.  I redact credentials before storage and ensure
an observability outage cannot affect deterministic constraints, graph routing,
or the user’s trip result.”

## Phase 7 — React activity view and a minimal HTTP bridge

### What we built

The frontend is one React/Vite page in `frontend/`.  It contains the six
deliberately small components from the project spec:

- `TripForm` validates ordinary browser input and starts a run.
- `AgentTimeline` is the main view: it translates safe `ExecutionEvent` types
  into an understandable sequence of tool calls, retries, constraints, loops,
  and human decisions.
- `CandidateList` preserves the investigated-city history.
- `RecommendationCard` shows only a candidate Python accepted.
- `HumanApproval` exposes the two graph inputs: accept or find another.
- `StateInspector` shows a collapsible, safe subset of graph state for learning.

The original graph needs an HTTP boundary before a browser can use it, so this
phase also adds a small FastAPI service.  It owns one `LangGraphTripAgent`, one
checkpointer, and one observer per browser thread in process memory.  It uses a
shared `httpx.AsyncClient` for the real weather and transport adapters.

```text
React form
   |
POST /trips
   |
server creates thread + background graph task
   |
GET /trips/{thread_id}          GET /trips/{thread_id}/events
        (poll safe state)             (poll safe timeline)
   |
awaiting_approval
   |
POST /trips/{thread_id}/accept  or  /reject
   |
same agent + same checkpointed thread resumes
```

Polling is intentionally used instead of Server-Sent Events for this learning
project.  The API starts each graph task in the background, immediately returns
`status="planning"`, and the browser polls every 900 ms until the task pauses
or finishes.  That makes the activity timeline update during real API calls
without adding streaming infrastructure.

The endpoints are:

- `POST /trips` — begin a background run.
- `GET /trips/{thread_id}` — obtain a safe UI state snapshot.
- `GET /trips/{thread_id}/events` — obtain the safe event timeline.
- `POST /trips/{thread_id}/accept` — resume with `accept`.
- `POST /trips/{thread_id}/reject` — resume with `find_another`.
- `GET /health` — local health check.

The service is intentionally not durable: process restart loses its threads,
checkpoints, and event history.  That matches the project's Phase 5
`InMemorySaver` scope.  A database is not needed to learn the frontend/graph
relationship.

### Interview explanation

“The frontend is a small window into the graph, not a second decision-maker.
It submits a typed request, renders safe events and snapshots from the server,
and sends exactly two possible human-resume commands.  The FastAPI layer keeps
the agent, checkpointer, and observer together under a thread ID, so polling,
approval, and candidate history all refer to the same workflow.  I chose
polling over SSE to keep the project small while still showing graph progress
live.  The browser never receives API keys, raw provider objects, or internal
checkpoint data.”

## Phase 8 — deterministic agent evaluation and planner comparison

### What we built

`app/evals/` contains ten typed `EvalCase` records.  Each one fixes a
`TripRequest`, controlled destinations, weather results, transport results, and
the destination that should be selected (or `None` for a correct no-match).
`MockWeatherProvider` and `MockTransportProvider` turn those fixtures into the
same typed models the graph normally receives.  They never call Open-Meteo,
Swiss Transport, OpenAI, or Langfuse.

```text
EvalCase
  ├─ TripRequest
  ├─ MockWeatherProvider
  ├─ MockTransportProvider
  └─ expected_destination
          |
          v
same LangGraph agent + Python hard constraints
          |
          v
typed CaseResult
```

The experiment evaluates the exact same ten cases twice:

- `planner_v1` is the old fixed-order baseline (`SequentialPlanner`).
- `planner_v2` ranks remaining controlled cities by simple, known preference
  tags such as `lake` and `old town`.

Both are deterministic Python policies.  This is intentional: it lets the
evaluation teach fair comparison without a paid, non-deterministic model call.
The graph still rejects a city if temperature, duration, transfers, or budget
fails.  The experiment changes only which valid candidate is investigated
first.

The runner measures recommendation correctness, hard-constraint violations,
average destinations investigated, graph steps, LLM calls, and tool calls.  A
constraint violation means the agent recommended a candidate whose Python
`accepted` value was false.  It is the most important metric because an agent
that recommends an unsafe trip is not acceptable even when its prose or
preference match sounds good.

The current deterministic run is:

```text
Metric                     planner_v1   planner_v2
Correct destination               60%         100%
Constraint violations              0%           0%
Avg cities tried                  1.5          1.5
Avg graph steps                   6.5          6.5
Avg LLM calls                     0.0          0.0
Avg tool calls                    3.0          3.0
```

The zero LLM-call metric is correct: neither evaluation planner calls a model.
If a later experiment compares prompts or LLM models, that metric will reveal
the quality/cost trade-off instead of hiding it.  The current report is printed
by `scripts/demo_phase_8.py`, while `tests/test_evals.py` makes the comparison
repeatable in CI.

### Langfuse and evals

```text
production/demo trace in Langfuse
        ↓
notice a bad selection or loop
        ↓
make its API observations a mocked EvalCase
        ↓
run old and changed planners on every case
        ↓
compare safety, quality, and cost metrics
```

Langfuse helps discover behavior worth testing.  The eval suite protects the
fix later, without requiring Langfuse credentials or a live model in every
test run.

### Interview explanation

“I evaluate the agent with a fixed dataset and mock providers so every run sees
the same observations.  The graph and hard constraints are unchanged between
versions; only the destination-selection policy differs.  That makes the
comparison fair.  My primary safety metric is constraint-violation rate: a
recommendation must never bypass deterministic Python checks.  Traces reveal
real failures, which I convert into regression cases; then I compare versions
on the full suite before claiming that a planner change is better.”

Never refactor working educational code into something more abstract unless you first explain why the refactor improves understanding.
