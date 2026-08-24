import type { FormEvent } from "react";

import type { TripRequestInput } from "../types";

export interface TripFormValues {
  origin: string;
  date: string;
  max_budget_chf: string;
  max_travel_minutes: number;
  min_temperature_c: number;
  max_transfers: number;
  preferences: string;
}

interface TripFormProps {
  value: TripFormValues;
  busy: boolean;
  onChange: (next: TripFormValues) => void;
  onSubmit: (input: TripRequestInput) => void;
}

export function TripForm({ value, busy, onChange, onSubmit }: TripFormProps) {
  function update<K extends keyof TripFormValues>(key: K, next: TripFormValues[K]) {
    onChange({ ...value, [key]: next });
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    onSubmit({
      ...value,
      preferences: value.preferences
        .split(",")
        .map((preference) => preference.trim())
        .filter(Boolean),
    });
  }

  return (
    <form className="trip-form" onSubmit={submit}>
      <div className="eyebrow">Request</div>
      <h2>Find a day out</h2>
      <label>
        From
        <input value={value.origin} onChange={(event) => update("origin", event.target.value)} />
      </label>
      <label>
        Date
        <input type="date" value={value.date} onChange={(event) => update("date", event.target.value)} />
      </label>
      <div className="form-grid">
        <label>
          Budget (CHF)
          <input
            type="number"
            min="1"
            value={value.max_budget_chf}
            onChange={(event) => update("max_budget_chf", event.target.value)}
          />
        </label>
        <label>
          Max travel (min)
          <input
            type="number"
            min="1"
            value={value.max_travel_minutes}
            onChange={(event) => update("max_travel_minutes", Number(event.target.value))}
          />
        </label>
        <label>
          Minimum °C
          <input
            type="number"
            value={value.min_temperature_c}
            onChange={(event) => update("min_temperature_c", Number(event.target.value))}
          />
        </label>
        <label>
          Max transfers
          <input
            type="number"
            min="0"
            value={value.max_transfers}
            onChange={(event) => update("max_transfers", Number(event.target.value))}
          />
        </label>
      </div>
      <label>
        Preferences
        <input
          value={value.preferences}
          onChange={(event) => update("preferences", event.target.value)}
          placeholder="lake, old town"
        />
      </label>
      <button className="button primary" disabled={busy} type="submit">
        {busy ? "Planning trip…" : "Find trip"}
      </button>
    </form>
  );
}
