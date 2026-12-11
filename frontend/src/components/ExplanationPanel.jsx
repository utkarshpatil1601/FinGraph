import { Sparkles, Network } from "lucide-react";
import { RiskBadge } from "./RiskBadge.jsx";

export function ExplanationPanel({ explanation, loading, error }) {
  if (loading) {
    return (
      <div className="xai-panel loading-state">
        <div className="shimmer-line" />
        <div className="shimmer-line short" />
        <div className="shimmer-line" />
      </div>
    );
  }

  if (error) {
    return (
      <div className="xai-panel">
        <div className="inline-alert warn">
          <strong>Explainability notice:</strong> {error}
        </div>
      </div>
    );
  }

  if (!explanation) {
    return (
      <div className="xai-panel muted-box">
        <Sparkles size={18} />
        <p>Select a transaction or click "Run GAT Explanation" to inspect graph attention weights.</p>
      </div>
    );
  }

  if (Array.isArray(explanation.participants)) {
    return (
      <div className="xai-panel">
        <div className="xai-header">
          <div>
            <span className="kicker">EXPLAINABLE AI · GAT ATTENTION</span>
            <h4>{explanation.transaction_ref}</h4>
            <p className="muted-text">
              {explanation.transaction_type} · Step {explanation.step} · {explanation.evaluation_period} period
            </p>
          </div>
          <span className="type-chip">
            {(Number(explanation.risk_score) * 100).toFixed(1)}% GAT score
          </span>
        </div>

        {explanation.participants.map((participant) => (
          <section className="attention-list" key={`${participant.role}-${participant.account_ref}`}>
            <h4>{participant.role === "sender" ? "Sender" : "Receiver"} · {participant.account_ref}</h4>
            <AttentionRow
              label="Transaction connection"
              detail={`${participant.direct_candidate_count} account candidate(s) for this transaction`}
              weight={participant.direct_attention_weight}
            />
            {participant.related_entities.map((entity) => (
              <AttentionRow
                key={`${entity.relationship}-${entity.entity_ref}`}
                label={`${entity.relationship.replaceAll("_", " ")} · ${entity.entity_type}`}
                detail={entity.entity_ref}
                weight={entity.attention_weight}
              />
            ))}
            {participant.historical_transactions.map((transaction) => (
              <AttentionRow
                key={transaction.transaction_ref}
                label={`Prior transaction · step ${transaction.step}`}
                detail={transaction.transaction_ref}
                weight={transaction.attention_weight}
              />
            ))}
          </section>
        ))}

        <div className="inline-alert warn">
          <strong>Attention is diagnostic:</strong> {explanation.attention_note}
        </div>
      </div>
    );
  }

  const neighbors = explanation.top_neighbors || explanation.attentions || [];
  const maxWeight = Math.max(
    0.01,
    ...neighbors.map((n) => Number(n.attention_weight ?? n.weight ?? 0))
  );

  return (
    <div className="xai-panel">
      <div className="xai-header">
        <div>
          <span className="kicker">EXPLAINABLE AI · GAT ATTENTION</span>
          <h4>{explanation.transaction_ref || "Transaction Attention Profile"}</h4>
        </div>
        {explanation.risk_level && <RiskBadge level={explanation.risk_level} />}
      </div>

      {explanation.summary && <p className="xai-summary">{explanation.summary}</p>}

      {neighbors.length > 0 ? (
        <div className="attention-list">
          {neighbors.slice(0, 8).map((item, idx) => {
            const weight = Number(item.attention_weight ?? item.weight ?? 0);
            const pct = Math.round((weight / maxWeight) * 100);
            return (
              <div className="attention-row" key={`${item.node_id || idx}-${idx}`}>
                <div className="attention-meta">
                  <span className="attention-node">
                    <Network size={13} />
                    <b>{item.node_type || item.relation || "Neighbor"}</b>
                    <code>{item.node_id || item.neighbor_id || item.target}</code>
                  </span>
                  <span className="attention-weight">{(weight * 100).toFixed(1)}%</span>
                </div>
                <div className="bar-track thin">
                  <div
                    className="bar-fill"
                    style={{ width: `${Math.max(4, pct)}%`, background: "var(--cyan)" }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      ) : (
        <p className="muted-text">No neighbor attention weights returned for this node.</p>
      )}
    </div>
  );
}

function AttentionRow({ label, detail, weight }) {
  const value = Math.max(0, Math.min(1, Number(weight) || 0));
  return (
    <div className="attention-row">
      <div className="attention-meta">
        <span className="attention-node">
          <Network size={13} />
          <b>{label}</b>
          <code>{detail}</code>
        </span>
        <span className="attention-weight">{(value * 100).toFixed(1)}%</span>
      </div>
      <div className="bar-track thin">
        <div className="bar-fill" style={{ width: `${Math.max(4, value * 100)}%`, background: "var(--cyan)" }} />
      </div>
    </div>
  );
}
