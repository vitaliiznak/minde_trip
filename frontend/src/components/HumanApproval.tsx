interface HumanApprovalProps {
  waiting: boolean;
  busy: boolean;
  onAccept: () => void;
  onFindAnother: () => void;
}

export function HumanApproval({ waiting, busy, onAccept, onFindAnother }: HumanApprovalProps) {
  if (!waiting) return null;

  return (
    <section className="approval" aria-label="Human approval">
      <div>
        <div className="eyebrow">Your decision</div>
        <strong>The graph is paused for your approval.</strong>
      </div>
      <div className="approval-actions">
        <button className="button secondary" disabled={busy} onClick={onFindAnother} type="button">
          Find another
        </button>
        <button className="button primary" disabled={busy} onClick={onAccept} type="button">
          Accept trip
        </button>
      </div>
    </section>
  );
}
