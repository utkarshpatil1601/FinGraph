import { useState } from "react";

export function RiskGauge({ score = 0, label = "Risk Probability", size = 156 }) {
  const pct = Math.max(0, Math.min(100, (Number(score) || 0) * 100));
  const strokeWidth = 12;
  const r = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * r;
  const arcLength = circumference * 0.75;
  const dashOffset = arcLength - (pct / 100) * arcLength;

  const color =
    pct >= 70 ? "var(--danger)" : pct >= 40 ? "var(--warn)" : "var(--emerald)";
  const band = pct >= 70 ? "HIGH" : pct >= 40 ? "MEDIUM" : "LOW";

  return (
    <div className="risk-gauge" style={{ width: size, height: size * 0.86 }}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke="var(--surface-border)"
          strokeWidth={strokeWidth}
          strokeDasharray={`${arcLength} ${circumference}`}
          strokeLinecap="round"
          transform={`rotate(135 ${size / 2} ${size / 2})`}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke={color}
          strokeWidth={strokeWidth}
          strokeDasharray={`${arcLength} ${circumference}`}
          strokeDashoffset={dashOffset}
          strokeLinecap="round"
          transform={`rotate(135 ${size / 2} ${size / 2})`}
          style={{ transition: "stroke-dashoffset 0.8s cubic-bezier(0.22,1,0.36,1), stroke 0.3s" }}
        />
      </svg>
      <div className="risk-gauge-center">
        <strong style={{ color }}>{pct.toFixed(1)}%</strong>
        <span>{band} RISK</span>
        <small>{label}</small>
      </div>
    </div>
  );
}

export function RiskDonutChart({ counts = { HIGH: 0, MEDIUM: 0, LOW: 0 } }) {
  const high = counts.HIGH || 0;
  const medium = counts.MEDIUM || 0;
  const low = counts.LOW || 0;
  const total = high + medium + low;

  const size = 148;
  const strokeWidth = 18;
  const r = (size - strokeWidth) / 2;
  const c = 2 * Math.PI * r;

  const segments = [
    { key: "HIGH", val: high, color: "var(--danger)" },
    { key: "MEDIUM", val: medium, color: "var(--warn)" },
    { key: "LOW", val: low, color: "var(--emerald)" },
  ];

  let offset = 0;

  return (
    <div className="donut-wrap">
      <div className="donut-svg-box">
        <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
          <circle
            cx={size / 2}
            cy={size / 2}
            r={r}
            fill="none"
            stroke="var(--surface-3)"
            strokeWidth={strokeWidth}
          />
          {total > 0 &&
            segments.map((seg) => {
              const len = (seg.val / total) * c;
              const el = (
                <circle
                  key={seg.key}
                  cx={size / 2}
                  cy={size / 2}
                  r={r}
                  fill="none"
                  stroke={seg.color}
                  strokeWidth={strokeWidth}
                  strokeDasharray={`${len} ${c - len}`}
                  strokeDashoffset={-offset}
                  transform={`rotate(-90 ${size / 2} ${size / 2})`}
                  style={{ transition: "stroke-dasharray 0.7s ease" }}
                />
              );
              offset += len;
              return el;
            })}
        </svg>
        <div className="donut-center">
          <strong>{total}</strong>
          <span>SCORED</span>
        </div>
      </div>
      <div className="donut-legend">
        {segments.map((seg) => (
          <div className="donut-legend-row" key={seg.key}>
            <span className="legend-dot" style={{ background: seg.color }} />
            <span className="legend-name">{seg.key}</span>
            <b>{seg.val}</b>
            <small>{total ? `${((seg.val / total) * 100).toFixed(0)}%` : "0%"}</small>
          </div>
        ))}
      </div>
    </div>
  );
}

export function TransactionTypeBarChart({ items = [] }) {
  const maxCount = Math.max(1, ...items.map((i) => i.count || 0));
  const colors = {
    TRANSFER: "var(--danger)",
    CASH_OUT: "var(--warn)",
    PAYMENT: "var(--cyan)",
    CASH_IN: "var(--emerald)",
    DEBIT: "var(--indigo)",
  };

  if (!items.length) {
    return <div className="chart-empty">No transaction distribution data available yet.</div>;
  }

  return (
    <div className="bar-chart">
      {items.map((item) => {
        const pct = Math.max(4, Math.round((item.count / maxCount) * 100));
        const barColor = colors[item.type] || "var(--emerald)";
        return (
          <div className="bar-row" key={item.type}>
            <div className="bar-meta">
              <span className="bar-label">{item.type}</span>
              <span className="bar-stats">
                <b>{item.count.toLocaleString()}</b> tx · $
                {Math.round(item.total_amount).toLocaleString()}
              </span>
            </div>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{ width: `${pct}%`, background: barColor }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function ModelComparisonChart({ comparison = {} }) {
  const [metric, setMetric] = useState("pr_auc");
  const models = [
    { key: "random_forest", label: "Random Forest (Baseline)", color: "var(--cyan)" },
    { key: "graphsage", label: "GraphSAGE (GNN v1)", color: "var(--emerald)" },
    { key: "gat", label: "GAT (Explainable GNN)", color: "var(--amber)" },
  ].filter((m) => comparison[m.key]);

  const metricsList = [
    { id: "pr_auc", label: "PR-AUC" },
    { id: "roc_auc", label: "ROC-AUC" },
    { id: "f1", label: "F1 Score" },
    { id: "recall", label: "Recall" },
    { id: "precision", label: "Precision" },
  ];

  if (!models.length) {
    return <div className="chart-empty">Model evaluation JSONs not found.</div>;
  }

  return (
    <div className="model-comp-wrap">
      <div className="metric-pills">
        {metricsList.map((m) => (
          <button
            key={m.id}
            type="button"
            className={`pill-btn ${metric === m.id ? "active" : ""}`}
            onClick={() => setMetric(m.id)}
          >
            {m.label}
          </button>
        ))}
      </div>
      <div className="bar-chart">
        {models.map((m) => {
          const val = Number(comparison[m.key]?.[metric] ?? 0);
          const pct = Math.max(2, Math.round(val * 100));
          return (
            <div className="bar-row" key={m.key}>
              <div className="bar-meta">
                <span className="bar-label">{m.label}</span>
                <span className="bar-stats">
                  <b>{(val * 100).toFixed(1)}%</b>
                </span>
              </div>
              <div className="bar-track">
                <div
                  className="bar-fill"
                  style={{ width: `${pct}%`, background: m.color }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function FeatureImportanceChart({ features = [] }) {
  const maxImp = Math.max(0.01, ...features.map((f) => f.importance || 0));

  if (!features.length) {
    return <div className="chart-empty">No feature importance data available.</div>;
  }

  return (
    <div className="bar-chart compact">
      {features.map((f) => {
        const pct = Math.max(3, Math.round((f.importance / maxImp) * 100));
        return (
          <div className="bar-row" key={f.feature}>
            <div className="bar-meta">
              <span className="bar-label mono">{f.feature}</span>
              <span className="bar-stats">{(f.importance * 100).toFixed(1)}%</span>
            </div>
            <div className="bar-track thin">
              <div
                className="bar-fill"
                style={{ width: `${pct}%`, background: "var(--emerald)" }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function Sparkline({ points = [12, 19, 15, 28, 24, 38, 35, 49], color = "var(--emerald)" }) {
  const w = 88;
  const h = 28;
  const max = Math.max(...points);
  const min = Math.min(...points);
  const span = max - min || 1;
  const coords = points
    .map((p, i) => {
      const x = (i / (points.length - 1)) * w;
      const y = h - ((p - min) / span) * (h - 6) - 3;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} className="sparkline">
      <polyline
        fill="none"
        stroke={color}
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={coords}
      />
    </svg>
  );
}
