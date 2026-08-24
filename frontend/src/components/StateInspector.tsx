import type { TripState } from "../types";

interface StateInspectorProps {
  state: TripState | null;
}

export function StateInspector({ state }: StateInspectorProps) {
  if (state === null) return null;

  const safeState = {
    thread_id: state.thread_id,
    current_node: state.current_node,
    graph_steps: state.graph_steps,
    destinations_tried: state.destinations_tried,
    current_destination: state.current_destination,
    constraint_results: state.constraint_results,
    retry_count: state.retry_count,
    status: state.status,
  };

  return (
    <details className="state-inspector">
      <summary>Learning / Developer View</summary>
      <pre>{JSON.stringify(safeState, null, 2)}</pre>
    </details>
  );
}
