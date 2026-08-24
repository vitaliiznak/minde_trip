export type TripStatus =
  | "planning"
  | "awaiting_approval"
  | "completed"
  | "no_match"
  | "error";

export interface TripRequestInput {
  origin: string;
  date: string;
  max_budget_chf: string;
  max_travel_minutes: number;
  min_temperature_c: number | null;
  max_transfers: number | null;
  preferences: string[];
}

export interface WeatherResult {
  location: string;
  date: string;
  max_temperature_c: number;
  min_temperature_c: number;
  precipitation_mm: number;
  precipitation_probability: number | null;
  summary: string;
}

export interface TransportOption {
  origin: string;
  destination: string;
  departure: string;
  arrival: string;
  duration_minutes: number;
  transfers: number;
  products: string[];
}

export interface CandidateTrip {
  destination: string;
  transport: TransportOption;
  weather: WeatherResult;
  estimated_transport_cost_chf: string;
  constraint_results: Record<string, boolean>;
  accepted: boolean;
  user_approved: boolean | null;
}

export interface TripRecommendation {
  summary: string;
  preference_fit: string;
}

export interface TripState {
  thread_id: string;
  status: TripStatus;
  candidates: CandidateTrip[];
  recommended_candidate: CandidateTrip | null;
  recommendation: TripRecommendation | null;
  current_node: string | null;
  graph_steps: number;
  destinations_tried: string[];
  current_destination: string | null;
  constraint_results: Record<string, boolean>;
  retry_count: number;
  error: string | null;
}

export interface ExecutionEvent {
  event_id: string;
  sequence: number;
  occurred_at: string;
  thread_id: string;
  event_type: string;
  name: string;
  destination: string | null;
  data: Record<string, unknown>;
  latency_ms: number | null;
}
