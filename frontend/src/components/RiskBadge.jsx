export function RiskBadge({ level, size = "md" }) {
  const normalized = String(level || "UNKNOWN").toUpperCase();
  let tone = "neutral";
  if (["HIGH", "CRITICAL", "FRAUD"].includes(normalized)) tone = "danger";
  else if (["MEDIUM", "INVESTIGATING", "NEEDS_REVIEW", "OPEN"].includes(normalized)) tone = "warn";
  else if (["LOW", "GENUINE", "RESOLVED", "HEALTHY", "CONNECTED"].includes(normalized)) tone = "safe";
  else if (["DISMISSED", "CLOSED", "PENDING"].includes(normalized)) tone = "muted";

  return (
    <span className={`fg-badge tone-${tone} size-${size}`}>
      <span className="fg-badge-dot" />
      {normalized.replace(/_/g, " ")}
    </span>
  );
}

export function formatCurrency(amount) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 2,
  }).format(Number(amount || 0));
}

export function formatNumber(value) {
  return new Intl.NumberFormat("en-US").format(value ?? 0);
}

export function formatDateTime(value) {
  if (!value) return "—";
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return String(value);
  return d.toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}
