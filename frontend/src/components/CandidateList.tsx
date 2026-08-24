import type { CandidateTrip } from "../types";

interface CandidateListProps {
  candidates: CandidateTrip[];
}

function duration(minutes: number) {
  const hours = Math.floor(minutes / 60);
  const remaining = minutes % 60;
  return hours > 0 ? `${hours}h ${String(remaining).padStart(2, "0")}m` : `${remaining}m`;
}

export function CandidateList({ candidates }: CandidateListProps) {
  return (
    <section className="candidates-panel">
      <div className="eyebrow">Candidate history</div>
      <h2>Cities investigated</h2>
      {candidates.length === 0 ? (
        <p className="muted">No cities checked yet.</p>
      ) : (
        <div className="candidate-list">
          {candidates.map((candidate) => {
            const failed = Object.entries(candidate.constraint_results)
              .filter(([, passed]) => !passed)
              .map(([name]) => name.replaceAll("_", " "));
            const selected = candidate.user_approved === true;
            const awaiting = candidate.accepted && candidate.user_approved === null;
            return (
              <article className={`candidate ${candidate.accepted ? "accepted" : "rejected"}`} key={candidate.destination}>
                <div className="candidate-title">
                  <h3>{candidate.destination}</h3>
                  <span className={`status-chip ${selected || awaiting ? "good" : "bad"}`}>
                    {selected ? "Selected" : awaiting ? "Awaiting you" : "Rejected"}
                  </span>
                </div>
                <p>
                  {candidate.weather.max_temperature_c}°C · {duration(candidate.transport.duration_minutes)} · CHF ~
                  {candidate.estimated_transport_cost_chf}
                </p>
                <small>
                  {failed.length > 0
                    ? `Rejected: ${failed.join(", ")}`
                    : candidate.user_approved === false
                      ? "You asked for another option"
                      : "All hard constraints passed"}
                </small>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
