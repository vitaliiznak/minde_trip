import type { ExecutionEvent } from "../types";

interface AgentTimelineProps {
  events: ExecutionEvent[];
  planning: boolean;
}

const visibleEvents = new Set([
  "agent_started",
  "destination_selected",
  "tool_completed",
  "retry",
  "constraint_passed",
  "constraint_failed",
  "candidate_accepted",
  "candidate_rejected",
  "interrupt",
  "human_response",
  "completed",
  "error",
]);

function eventText(event: ExecutionEvent): string {
  if (event.event_type === "agent_started") return "Request parsed — starting the graph";
  if (event.event_type === "destination_selected") return `Trying ${event.destination}`;
  if (event.event_type === "retry") {
    return `Retry ${String(event.data.retry_number)}/3 for ${event.name}`;
  }
  if (event.event_type === "tool_completed" && event.name === "weather_api") {
    const result = event.data.output as { result?: { max_temperature_c?: number; summary?: string } };
    return `Weather: ${result.result?.max_temperature_c ?? "?"}°C · ${result.result?.summary ?? "loaded"}`;
  }
  if (event.event_type === "tool_completed" && event.name === "transport_api") {
    const result = event.data.output as { result?: { duration_minutes?: number; transfers?: number } };
    return `Transport: ${result.result?.duration_minutes ?? "?"} min · ${result.result?.transfers ?? "?"} transfer(s)`;
  }
  if (event.event_type === "constraint_failed") return `${humanize(event.name)} requirement failed`;
  if (event.event_type === "constraint_passed") return `${humanize(event.name)} requirement passed`;
  if (event.event_type === "candidate_rejected") return `${event.destination} rejected — trying another city`;
  if (event.event_type === "candidate_accepted") return `${event.destination} passed all hard constraints`;
  if (event.event_type === "interrupt") return `Waiting for your decision on ${event.destination}`;
  if (event.event_type === "human_response") return `You chose: ${String(event.data.response)}`;
  if (event.event_type === "completed") return "Trip accepted — planning complete";
  if (event.event_type === "error") return `${event.name} encountered a technical error`;
  return event.name;
}

function humanize(value: string) {
  return value.replaceAll("_", " ");
}

function marker(event: ExecutionEvent) {
  if (event.event_type === "constraint_failed" || event.event_type === "candidate_rejected" || event.event_type === "error") return "×";
  if (event.event_type === "retry") return "↻";
  if (event.event_type === "destination_selected") return "→";
  if (event.event_type === "tool_completed") return event.name === "weather_api" ? "☀" : "↗";
  if (event.event_type === "interrupt") return "?";
  return "✓";
}

export function AgentTimeline({ events, planning }: AgentTimelineProps) {
  const timeline = events.filter((event) => visibleEvents.has(event.event_type));

  return (
    <section className="timeline-panel" aria-live="polite">
      <div className="panel-heading">
        <div>
          <div className="eyebrow">Agent activity</div>
          <h2>{planning ? "Working through options" : "Trip activity"}</h2>
        </div>
        {planning && <span className="live-pill">Live</span>}
      </div>
      {timeline.length === 0 ? (
        <div className="empty-state">Your trip’s decisions and tool results will appear here.</div>
      ) : (
        <ol className="timeline">
          {timeline.map((event) => (
            <li className={`timeline-item ${event.event_type}`} key={event.event_id}>
              <span className="timeline-marker">{marker(event)}</span>
              <div>
                <p>{eventText(event)}</p>
                {event.latency_ms !== null && <small>{event.latency_ms.toFixed(0)} ms</small>}
              </div>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
