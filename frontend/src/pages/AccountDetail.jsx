import { useEffect, useState } from "react";
import { ArrowLeft, FolderPlus, Network } from "lucide-react";
import { createCase, getAccountDetail, getAccountRisk } from "../api.js";
import { formatCurrency, RiskBadge } from "../components/RiskBadge.jsx";
import { RiskGauge } from "../components/Visualizations.jsx";

export function AccountDetailPage({ accountRef, navigate, notify, onOpenNetwork }) {
  const [detail, setDetail] = useState(null);
  const [risk, setRisk] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    setLoading(true);
    Promise.allSettled([
      getAccountDetail(accountRef),
      getAccountRisk(accountRef),
    ])
      .then(([detailRes, riskRes]) => {
        if (!active) return;
        if (detailRes.status === "fulfilled") setDetail(detailRes.value);
        if (riskRes.status === "fulfilled") setRisk(riskRes.value);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [accountRef]);

  async function handleOpenCase() {
    try {
      const created = await createCase({
        title: `Account investigation: ${accountRef}`,
        priority: risk?.risk_level === "HIGH" ? "HIGH" : "MEDIUM",
        account_ref: accountRef,
        evidence_summary: risk
          ? `Account risk ${risk.risk_level} (${((risk.aggregated_risk_score ?? risk.risk_score ?? 0) * 100).toFixed(1)}%).`
          : "Manual account review.",
      });
      notify(`Created case ${created.case_ref}`, "success");
      navigate(`/cases/${created.id}`);
    } catch (err) {
      notify(err.message, "error");
    }
  }

  if (loading) return <div className="panel"><div className="shimmer-block" /></div>;
  if (!detail) return <div className="panel">Account {accountRef} not found in ledger.</div>;

  const score = risk?.aggregated_risk_score ?? risk?.max_risk_score ?? risk?.risk_score ?? 0;

  return (
    <div className="page-stack fade-in-up">
      <div className="page-header">
        <div>
          <button type="button" className="back-link" onClick={() => navigate("/accounts")}>
            <ArrowLeft size={15} /> Back to Accounts
          </button>
          <h1 className="mono">{detail.account_ref}</h1>
          <p>
            {detail.total_tx_count} transactions · {detail.fraud_tx_count} fraud-labelled
          </p>
        </div>
        <div className="header-actions">
          <button type="button" className="btn-ghost" onClick={() => onOpenNetwork(accountRef)}>
            <Network size={15} /> Open in Network Explorer
          </button>
          <button type="button" className="btn-primary" onClick={handleOpenCase}>
            <FolderPlus size={15} /> Escalate to Case
          </button>
        </div>
      </div>

      <div className="grid-2-col">
        <div className="panel detail-card">
          <span className="kicker">ACCOUNT LEDGER SUMMARY</span>
          <div className="kv-grid">
            <div><label>Sent Count</label><strong className="mono">{detail.sent_count}</strong></div>
            <div><label>Received Count</label><strong className="mono">{detail.received_count}</strong></div>
            <div><label>Total Sent</label><strong className="mono">{formatCurrency(detail.total_sent_amount)}</strong></div>
            <div><label>Total Received</label><strong className="mono">{formatCurrency(detail.total_received_amount)}</strong></div>
          </div>
        </div>

        <div className="panel gauge-card">
          <RiskGauge score={score} label="Aggregated Account Risk" />
          <div className="gauge-side">
            <span className="kicker">ACCOUNT-LEVEL PREDICTION</span>
            <h3>{risk ? `${risk.risk_level} EXPOSURE` : "No GNN Assessments Yet"}</h3>
            <p className="muted-text">
              Aggregates connected transaction risk scores and neighborhood exposure for {accountRef}.
            </p>
          </div>
        </div>
      </div>

      <div className="panel table-panel">
        <div className="panel-head">
          <div>
            <span className="kicker">RECENT ACTIVITY</span>
            <h3>Account Transactions</h3>
          </div>
        </div>
        <table className="fg-table">
          <thead>
            <tr>
              <th>Ref</th>
              <th>Type</th>
              <th>Amount</th>
              <th>Counterparty</th>
              <th>Label</th>
            </tr>
          </thead>
          <tbody>
            {detail.recent_transactions.map((tx) => (
              <tr
                key={tx.id}
                className="clickable-row"
                onClick={() => navigate(`/transactions/${tx.id}`)}
              >
                <td className="mono"><strong>{tx.transaction_ref}</strong></td>
                <td><span className="type-chip">{tx.transaction_type}</span></td>
                <td className="mono">{formatCurrency(tx.amount)}</td>
                <td className="mono">
                  {tx.sender_account === accountRef ? `→ ${tx.receiver_account}` : `← ${tx.sender_account}`}
                </td>
                <td>
                  {tx.is_fraud ? <RiskBadge level="FRAUD" size="sm" /> : <RiskBadge level="GENUINE" size="sm" />}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
