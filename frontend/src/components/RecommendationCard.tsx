import type { CandidateTrip, TripRecommendation } from "../types";

interface RecommendationCardProps {
  candidate: CandidateTrip | null;
  recommendation: TripRecommendation | null;
}

export function RecommendationCard({ candidate, recommendation }: RecommendationCardProps) {
  if (candidate === null || recommendation === null) {
    return (
      <section className="recommendation-card quiet">
        <div className="eyebrow">Recommendation</div>
        <h2>No recommendation yet</h2>
        <p>The agent will offer a city only after Python confirms every hard constraint.</p>
      </section>
    );
  }

  return (
    <section className="recommendation-card">
      <div className="eyebrow">Recommendation</div>
      <div className="recommendation-title">
        <h2>{candidate.destination}</h2>
        <span>{candidate.weather.max_temperature_c}°C</span>
      </div>
      <p className="recommendation-metrics">
        {candidate.transport.duration_minutes} min · {candidate.transport.transfers} transfer(s) · CHF ~
        {candidate.estimated_transport_cost_chf}
      </p>
      <p>{recommendation.summary}</p>
      <p className="muted">{recommendation.preference_fit}</p>
    </section>
  );
}
