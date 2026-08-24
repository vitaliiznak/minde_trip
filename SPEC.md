AI Weekend Trip Agent — One-Day Interview Project

Build a small full-stack agentic application specifically for learning the production AI-system concepts most relevant to the Mindera Senior AI Engineer interview.

The goal is not to build a complete travel product.

The goal is to understand and be able to explain:

what an agent loop is

LangGraph state/nodes/edges

conditional routing

retries vs agent loops

tool calling

real external APIs

async/parallel tools

deterministic logic vs LLM reasoning

checkpoints

human-in-the-loop

Langfuse observability

evals

prompt/agent experiments

The complete project should be understandable in one day.

1. Product

User asks:

Find me a sunny day trip from Zurich this Saturday, under CHF 150, maximum 3 hours each way.

The agent:

Understand request
↓
Choose destination
↓
┌─────────────────────┐
│ Call real APIs │
│ │
│ transport │
│ weather │
└─────────┬───────────┘
↓
Check hard constraints
↓
Evaluate candidate
↓
Suitable?
/ \
 NO YES
↓ ↓
choose another recommend
destination ↓
↑ interrupt()
└──── LOOP ↓
user approval
↓
END

Example:

Try Lucerne

Train:
1h 02m ✓

Weather:
15°C / rain ✗

Minimum requested:
20°C

→ reject Lucerne

Try Lugano

Train:
2h 05m ✓

Weather:
24°C / sunny ✓

Budget estimate:
CHF 110 ✓

→ recommend Lugano

2. Stack

Backend

Use:

Python 3.12+

FastAPI

Pydantic v2

LangGraph

OpenAI API

httpx

Langfuse

pytest

Frontend

Use:

React

TypeScript

Vite

Keep the frontend small.

Persistence

Initially:

InMemorySaver

Do not configure Postgres.

3. Explicitly DO NOT add

Do not add unless all core learning goals are already complete:

Ticketmaster

currency APIs

RAG

embeddings

pgvector

MCP

CrewAI

AutoGen

PydanticAI

Postgres

Redis

Celery

Docker

authentication

deployment infrastructure

Keep the project focused.

4. External APIs

Use exactly two real external business APIs.

Open-Meteo

Use for:

geocode_location(city)
get_weather(city, date)

Return a typed model containing:

class WeatherResult(BaseModel):
location: str
date: date
max_temperature_c: float
min_temperature_c: float
precipitation_mm: float
precipitation_probability: float | None
summary: str

Swiss Transport API

Use:

transport.opendata.ch

Tool:

search_connections(
origin: str,
destination: str,
date: date,
)

Return:

class TransportOption(BaseModel):
origin: str
destination: str

    departure: datetime
    arrival: datetime

    duration_minutes: int
    transfers: int

    products: list[str]

Use a reasonable daytime departure window.

Do not build a complete transport search engine.

5. LLM

Use OpenAI for:

choosing which destination to investigate

deciding which valid candidate best matches preferences

generating a concise recommendation

Do NOT ask the LLM to determine objective constraints.

Use structured output with Pydantic.

class PlannerDecision(BaseModel):
action: Literal[
"investigate",
"accept",
"finish_no_match"
]

    destination: str | None

    reason: str
    confidence: float

6. Trip request

class TripRequest(BaseModel):
origin: str = "Zurich"

    date: date

    max_budget_chf: Decimal = Decimal("150")
    max_travel_minutes: int = 180

    min_temperature_c: float | None = 20
    max_transfers: int | None = 2

    preferences: list[str] = []

Example:

{
"origin": "Zurich",
"date": "2026-08-29",
"max_budget_chf": 150,
"max_travel_minutes": 180,
"min_temperature_c": 20,
"max_transfers": 2,
"preferences": [
"lake",
"old town"
]
}

7. Controlled destination list

Use:

DESTINATIONS = [
"Lucerne",
"Bern",
"Basel",
"Lausanne",
"Lugano",
"Montreux",
"Interlaken",
"St. Gallen",
]

The LLM chooses among these.

This keeps:

behavior understandable

evals reproducible

loops bounded

8. LangGraph state

Create explicit typed state.

class TripState(TypedDict):
request: TripRequest

    available_destinations: list[str]
    destinations_tried: list[str]

    current_destination: str | None

    transport: TransportOption | None
    weather: WeatherResult | None

    current_candidate: CandidateTrip | None
    candidates: list[CandidateTrip]

    best_candidate: CandidateTrip | None

    planner_decision: PlannerDecision | None

    graph_steps: int

    status: str

    execution_events: list[ExecutionEvent]

9. Candidate model

class CandidateTrip(BaseModel):
destination: str

    transport: TransportOption
    weather: WeatherResult

    estimated_transport_cost_chf: Decimal

    constraint_results: dict[str, bool]

    accepted: bool

10. Cost estimation

Swiss Transport API does not need to provide pricing.

Use an explicitly synthetic estimator.

Example:

def estimate_transport_cost(
duration_minutes: int,
) -> Decimal:
hours = Decimal(duration_minutes) / Decimal(60)

    return (hours * Decimal("25")).quantize(
        Decimal("0.01")
    )

Clearly label this everywhere as:

estimated transport cost

Never imply it is an actual SBB fare.

11. Deterministic constraint evaluation

Use normal Python.

Example:

travel_ok = (
transport.duration_minutes
<= request.max_travel_minutes
)

temperature_ok = (
request.min_temperature_c is None
or weather.max_temperature_c >= request.min_temperature_c
)

transfer_ok = (
request.max_transfers is None
or transport.transfers
<= request.max_transfers
)

budget_ok = (
estimated_transport_cost
<= request.max_budget_chf
)

Produce:

{
"travel_time": True,
"temperature": False,
"transfers": True,
"budget": True
}

This distinction must be obvious:

Hard constraints
→ Python

Subjective planning
→ LLM

12. LangGraph

Use nodes approximately like:

START
↓
initialize
↓
choose_destination
↓
gather_data
↓
check_constraints
↓
evaluate_candidate
↓
route_candidate

Routing:

                evaluate
                   ↓
            candidate valid?
              /          \
            NO            YES
            ↓              ↓
     save rejected    save candidate
            ↓              ↓

more destinations? recommend
/ \ ↓
YES NO human_review
↓ ↓ ↓
choose best available interrupt()
again or none ↓
END

13. Required agent loop

There must be at least one genuine LangGraph loop:

choose_destination
↓
investigate
↓
constraint failure
↓
choose_destination

Example:

Lucerne
↓
weather fails
↓
Lugano
↓
passes

This is an agent loop, not a retry.

Protect the loop:

MAX_DESTINATIONS = 5
MAX_GRAPH_STEPS = 20

If limits are reached:

return best candidate found, or

return no_match

Never allow infinite loops.

14. Parallel tools

For each destination:

           destination
          /           \
         ↓             ↓

transport API weather API
\ /
\ /
merge

Run concurrently using:

await asyncio.gather(...)

This should demonstrate async tool execution.

15. Retry behavior

Retries are for technical failures only.

Implement a reusable retry wrapper.

Retry:

timeout

connection failure

HTTP 429

HTTP 500–599

temporary OpenAI failure

Maximum:

MAX_RETRIES = 3

Backoff:

0.5 sec
1 sec
2 sec

Example:

Open-Meteo
↓
timeout
↓
retry #1
↓
success

This is a retry.

Compare:

Lucerne unsuitable
↓
try Lugano

That is an agent loop.

Make this distinction visible in code and UI.

16. Graceful tool failure

If one API permanently fails:

Do not crash the entire graph unnecessarily.

Example:

Weather API unavailable after retries
↓
candidate cannot be safely evaluated
↓
mark candidate unavailable
↓
try another destination

Record the error.

17. Human-in-the-loop

Once a recommendation is found:

Recommended:

Lugano
24°C
2h05 travel
CHF ~105 estimated

[Accept]
[Find another]

Use real LangGraph:

interrupt(...)

The graph should pause.

Store checkpoint using the current thread_id.

Resume with:

Command(resume=...)

If user clicks:

Accept

status → completed

Find another

mark current candidate rejected by user
↓
resume graph
↓
choose another destination

This produces another useful graph loop.

18. Checkpoints

Use:

InMemorySaver()

Every run must have:

thread_id

Demonstrate:

graph runs
↓
recommendation
↓
interrupt()
↓
checkpoint
↓
frontend waits
↓
user clicks Find another
↓
Command(resume=...)
↓
graph continues

This is one of the most important learning pieces.

19. Execution events

Do NOT show hidden chain-of-thought.

Create safe execution events.

class ExecutionEvent(BaseModel):
id: str
timestamp: datetime

    type: Literal[
        "node_started",
        "node_completed",

        "destination_selected",

        "tool_started",
        "tool_completed",

        "retry",

        "constraint_passed",
        "constraint_failed",

        "candidate_rejected",
        "candidate_accepted",

        "interrupt",
        "human_response",

        "error",
        "completed"
    ]

    title: str
    details: dict

Example:

Choosing destination

→ Lucerne

Calling transport API

✓ Train found
1h02
0 transfers

Calling weather API

✓ Weather loaded
15°C

✗ Temperature requirement failed

↻ Looking for another destination

→ Lugano

20. Langfuse — observability platform

Use Langfuse as the primary observability tool.

One complete trip request = one trace.

Example:

trip-search / thread-abc

├── initialize
│
├── choose_destination
│ └── OpenAI generation
│
├── investigate: Lucerne
│ ├── transport_api
│ └── weather_api
│
├── check_constraints
│
├── choose_destination
│ └── OpenAI generation
│
├── investigate: Lugano
│ ├── transport_api
│ └── weather_api
│
├── check_constraints
│
└── human_review

Record:

thread ID

destination

graph node

tool

tool input

sanitized tool result

API response status

latency

retries

errors

LLM model

LLM input/output

token usage

estimated LLM cost

graph steps

destinations tried

final recommendation

Never record:

API keys

authorization headers

secrets

21. Important observability concepts to learn

Document in LEARNING.md:

Trace

The complete trip-planning execution.

Span

One operation inside the trace.

Example:

transport_api

Generation

One LLM invocation.

Example:

choose_destination

Be able to explain:

Trace
├── Span
├── Generation
├── Span
└── Generation

22. Frontend

Build one small React page.

Main purpose:

See what the agent is doing.

Layout:

┌─────────────────────────────────────────────────────────┐
│ Weekend Trip Agent │
├──────────────────┬──────────────────────────────────────┤
│ REQUEST │ AGENT ACTIVITY │
│ │ │
│ From: Zurich │ ✓ Request parsed │
│ Date: Saturday │ │
│ Budget: CHF 150 │ 🤖 Choosing destination │
│ Max: 3h │ │
│ Min: 20°C │ → Lucerne │
│ │ 🚆 transport: 1h02 ✓ │
│ [Find Trip] │ ☀ weather: 15°C ✗ │
│ │ │
│ │ ↻ Trying another destination │
│ │ │
│ │ → Lugano │
│ │ 🚆 transport: 2h05 ✓ │
│ │ ☀ weather: 24°C ✓ │
├──────────────────┴──────────────────────────────────────┤
│ RECOMMENDATION │
│ │
│ Lugano │
│ 24°C · 2h05 · CHF ~105 │
│ │
│ [Accept] [Find another] │
└─────────────────────────────────────────────────────────┘

23. Frontend components

Create:

TripForm
AgentTimeline
CandidateList
RecommendationCard
HumanApproval
StateInspector

Keep them simple.

24. Trip form

Inputs:

origin

date

max budget

maximum travel minutes

minimum temperature

maximum transfers

preferences

Defaults:

Zurich
CHF 150
180 minutes
20°C
2 transfers

Button:

Find trip

25. Agent timeline

Most important frontend element.

Render events live:

✓ Request parsed

🤖 Choosing destination

→ Lucerne

🚆 Transport
1h02 · direct

🌤 Weather
15°C

✗ Temperature constraint

↻ Agent loop:
searching another destination

→ Lugano

🚆 Transport
2h05 · 1 transfer

🌤 Weather
24°C

✓ All hard constraints passed

✓ Candidate selected

Retry example:

🌤 Weather API

⚠ Timeout

↻ Retry 1/3

✓ Success

This makes retry vs loop visually obvious.

26. Candidate history

Show:

Destinations investigated

Lucerne
15°C
1h02
Rejected: temperature

Lugano
24°C
2h05
Selected

This makes graph cycles easier to understand.

27. State inspector

Add collapsible:

Learning / Developer View

Show safe state:

{
"current_node": "human_review",
"graph_steps": 8,

"destinations_tried": [
"Lucerne",
"Lugano"
],

"current_destination": "Lugano",

"constraint_results": {
"travel_time": true,
"temperature": true,
"transfers": true,
"budget": true
},

"status": "waiting_for_human"
}

Also display:

Thread ID
Current graph node
Retry count

28. FastAPI endpoints

Implement:

POST /trips

Starts graph.

GET /trips/{thread_id}

Returns safe current state.

GET /trips/{thread_id}/events

Prefer Server-Sent Events.

If SSE takes too much time, polling is acceptable.

POST /trips/{thread_id}/accept

Resume graph.

POST /trips/{thread_id}/reject

Resume graph and search another destination.

GET /health

29. Evals

Build a small eval system.

Use mock API providers, not real weather/transport.

Architecture:

WeatherProvider
├── RealWeatherProvider
└── MockWeatherProvider

TransportProvider
├── RealTransportProvider
└── MockTransportProvider

This allows:

Development/demo
→ real APIs

Evals/tests
→ deterministic mock APIs

30. Eval dataset

Create 10 cases.

Example:

REQUEST

origin: Zurich
max travel: 180 min
min temperature: 20°C

MOCK RESULTS

Lucerne
60 min
15°C

Lugano
125 min
24°C

EXPECTED

Lugano

Another:

Bern
80 min
22°C

Lugano
200 min
25°C

EXPECTED

Bern

because Lugano exceeds travel limit

31. Eval metrics

Measure:

recommendation correctness
constraint violation rate
average destinations investigated
average graph steps
average LLM calls
average tool calls

Most important:

constraint violation rate

Hard constraints should not knowingly be violated.

32. Prompt experiment

Have:

planner_v1
planner_v2

Run both against the same 10 eval cases.

Example:

                         V1       V2

Correct destination 70% 90%
Constraint violations 10% 0%
Avg destinations tried 2.0 2.5
Avg LLM calls 2.4 2.8

Store experiment/eval information in Langfuse where straightforward.

Do not over-engineer integration.

33. Langfuse + evals relationship

Understand this architecture:

Production/demo
↓
Langfuse traces
↓
find bad behavior
↓
turn failure into eval case
↓
run eval suite
↓
modify prompt/graph
↓
compare

This concept is more important than implementing every Langfuse feature.

34. Tests

Use pytest.

Test:

constraint functions

cost estimator

response parsing

API provider adapters

retries

retry exhaustion

graph routing

agent loop

MAX_DESTINATIONS

checkpoint

interrupt

resume accept

resume reject

eval runner

Use mocked APIs and mocked LLMs for most tests.

35. Project structure

backend/
app/
main.py

    api/
      trips.py

    graph/
      state.py
      nodes.py
      routing.py
      workflow.py
      checkpoint.py

    agents/
      planner.py
      prompts.py

    tools/
      weather.py
      transport.py

    providers/
      weather/
        base.py
        open_meteo.py
        mock.py

      transport/
        base.py
        swiss_transport.py
        mock.py

    models/
      trip.py
      execution.py

    observability/
      langfuse.py

    evals/
      dataset.py
      runner.py
      metrics.py

tests/

frontend/
src/
components/
TripForm.tsx
AgentTimeline.tsx
CandidateList.tsx
RecommendationCard.tsx
HumanApproval.tsx
StateInspector.tsx

    api/
      client.ts

    App.tsx

36. One-day implementation sequence

Do this in exactly this order.

Phase 1 — 45 minutes

Build:

Pydantic models
Open-Meteo client
Swiss Transport client

Test manually.

Phase 2 — 45 minutes

Build a simple Python agent loop without LangGraph:

choose destination
↓
call APIs
↓
check constraints
↓
choose another if bad

Understand the basic agent.

Phase 3 — 90 minutes

Convert to LangGraph.

Learn:

State
Node
Edge
Conditional edge
Loop

Make Lucerne → Lugano loop work.

Phase 4 — 45 minutes

Implement:

retry
timeout
backoff
MAX_DESTINATIONS
MAX_GRAPH_STEPS

Simulate at least one failure.

Phase 5 — 45 minutes

Implement:

InMemorySaver
thread_id
interrupt()
Command(resume=...)

Test:

recommend
↓
pause
↓
reject
↓
continue search

Phase 6 — 60 minutes

Integrate Langfuse.

Inspect one run manually.

Understand:

trace
span
generation
tool call
tokens
latency
errors

Phase 7 — 60 minutes

Build minimal React frontend.

Prioritize:

timeline
candidate history
recommendation
Approve / Find another
state inspector

Do not polish.

Phase 8 — 60 minutes

Create:

10 eval cases
mock providers
planner_v1 vs planner_v2
metrics

Run comparison.

Phase 9 — remaining time

Review code and LEARNING.md.

Do NOT add new technologies.

37. LEARNING.md

Create this file from the beginning.

Explain using examples from this project:

Agent

Why this is more than a single LLM call.

Tool calling

How the application connects reasoning to real APIs.

Agent loop

Why:

Lucerne → reject → Lugano

is a loop.

Retry

Why:

weather timeout → retry weather

is different.

State

What information LangGraph carries between nodes.

Node

One graph operation.

Edge

Transition between nodes.

Conditional edge

Decision-driven routing.

Checkpoint

Saved graph state.

Thread

Identity of one workflow execution.

Interrupt

Pause execution.

Resume

Continue from a saved checkpoint.

HITL

Human participates in the workflow.

Langfuse trace

Complete execution.

Span

Operation inside trace.

Generation

LLM invocation.

Eval

Repeatable measurement of agent quality.

Experiment

Comparison of agent/prompt versions.

38. Codex implementation rules

Do not build everything at once.

Implement phase-by-phase.

After each phase:

run tests

run a small demonstration

explain what changed

update LEARNING.md

stop

Prefer:

explicit code

strong typing

small functions

easy-to-follow graph structure

Avoid:

excessive abstractions

unnecessary design patterns

premature infrastructure

unnecessary dependencies

The final application should be small enough that the complete architecture can be explained on a whiteboard in 10 minutes.
