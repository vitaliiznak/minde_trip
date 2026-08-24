import type { ExecutionEvent, TripRequestInput, TripState } from "../types";

const baseUrl = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${baseUrl}${path}`, {
    headers: { "Content-Type": "application/json", ...options?.headers },
    ...options,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(body.detail ?? "The trip service could not complete the request.");
  }
  return response.json() as Promise<T>;
}

export function startTrip(input: TripRequestInput): Promise<TripState> {
  return request<TripState>("/trips", { method: "POST", body: JSON.stringify(input) });
}

export function getTrip(threadId: string): Promise<TripState> {
  return request<TripState>(`/trips/${threadId}`);
}

export function getEvents(threadId: string): Promise<ExecutionEvent[]> {
  return request<ExecutionEvent[]>(`/trips/${threadId}/events`);
}

export function acceptTrip(threadId: string): Promise<TripState> {
  return request<TripState>(`/trips/${threadId}/accept`, { method: "POST" });
}

export function rejectTrip(threadId: string): Promise<TripState> {
  return request<TripState>(`/trips/${threadId}/reject`, { method: "POST" });
}
