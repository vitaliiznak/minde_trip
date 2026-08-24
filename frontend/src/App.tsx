import { useEffect, useMemo, useState } from "react";

import { acceptTrip, getEvents, getTrip, rejectTrip, startTrip } from "./api/client";
import { AgentTimeline } from "./components/AgentTimeline";
import { CandidateList } from "./components/CandidateList";
import { HumanApproval } from "./components/HumanApproval";
import { RecommendationCard } from "./components/RecommendationCard";
import { TripForm, type TripFormValues } from "./components/TripForm";
import { StateInspector } from "./components/StateInspector";
import type { ExecutionEvent, TripRequestInput, TripState } from "./types";

function nextSaturday() {
  const date = new Date();
  const daysUntilSaturday = (6 - date.getDay() + 7) % 7 || 7;
  date.setDate(date.getDate() + daysUntilSaturday);
  return date.toISOString().slice(0, 10);
}

const initialForm: TripFormValues = {
  origin: "Zurich",
  date: nextSaturday(),
  max_budget_chf: "150",
  max_travel_minutes: 180,
  min_temperature_c: 20,
  max_transfers: 2,
  preferences: "lake, old town",
};

export default function App() {
  const [form, setForm] = useState(initialForm);
  const [trip, setTrip] = useState<TripState | null>(null);
  const [events, setEvents] = useState<ExecutionEvent[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const planning = trip?.status === "planning";
  const waiting = trip?.status === "awaiting_approval";

  async function refresh(threadId: string) {
    const [nextTrip, nextEvents] = await Promise.all([getTrip(threadId), getEvents(threadId)]);
    setTrip(nextTrip);
    setEvents(nextEvents);
  }

  useEffect(() => {
    if (trip?.thread_id === undefined || !planning) return;
    const interval = window.setInterval(() => {
      refresh(trip.thread_id).catch((reason: unknown) => setError(messageFrom(reason)));
    }, 900);
    return () => window.clearInterval(interval);
  }, [planning, trip?.thread_id]);

  async function findTrip(input: TripRequestInput) {
    setBusy(true);
    setError(null);
    setEvents([]);
    try {
      const nextTrip = await startTrip(input);
      setTrip(nextTrip);
      await refresh(nextTrip.thread_id);
    } catch (reason) {
      setError(messageFrom(reason));
    } finally {
      setBusy(false);
    }
  }

  async function decide(action: "accept" | "find_another") {
    if (trip === null) return;
    setBusy(true);
    setError(null);
    try {
      const nextTrip = action === "accept" ? await acceptTrip(trip.thread_id) : await rejectTrip(trip.thread_id);
      setTrip(nextTrip);
      await refresh(nextTrip.thread_id);
    } catch (reason) {
      setError(messageFrom(reason));
    } finally {
      setBusy(false);
    }
  }

  const activityLabel = useMemo(() => {
    if (trip === null) return "Ready when you are";
    if (planning) return "Agent is planning";
    if (waiting) return "Your approval needed";
    if (trip.status === "completed") return "Trip accepted";
    if (trip.status === "no_match") return "No matching trip";
    return "Trip needs attention";
  }, [planning, trip, waiting]);

  return (
    <main className="app-shell">
      <header className="hero">
        <div>
          <p className="eyebrow">LangGraph learning project</p>
          <h1>Weekend Trip Agent</h1>
          <p>Watch a typed planning graph investigate cities, evaluate hard limits, and wait for your decision.</p>
        </div>
        <div className={`run-status ${planning ? "active" : ""}`}>{activityLabel}</div>
      </header>

      {error && <div className="error-banner">{error}</div>}

      <section className="workspace">
        <aside className="request-panel">
          <TripForm busy={busy || planning} onChange={setForm} onSubmit={findTrip} value={form} />
          {trip !== null && <p className="thread-id">Thread: {trip.thread_id}</p>}
        </aside>
        <AgentTimeline events={events} planning={planning} />
      </section>

      <section className="results-grid">
        <CandidateList candidates={trip?.candidates ?? []} />
        <RecommendationCard candidate={trip?.recommended_candidate ?? null} recommendation={trip?.recommendation ?? null} />
      </section>

      <HumanApproval busy={busy || planning} onAccept={() => decide("accept")} onFindAnother={() => decide("find_another")} waiting={waiting} />
      <StateInspector state={trip} />
    </main>
  );
}

function messageFrom(reason: unknown) {
  return reason instanceof Error ? reason.message : "The trip service could not complete the request.";
}
