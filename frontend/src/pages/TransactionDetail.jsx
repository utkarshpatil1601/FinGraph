import { useEffect, useState } from "react";
import { ArrowLeft, FolderPlus, Network, Sparkles } from "lucide-react";
import {
  assessTransactionWithGnn,
  createCase,
  getGatTransactionExplanation,
  getTransaction,
} from "../api.js";
import { ExplanationPanel } from "../components/ExplanationPanel.jsx";
import { formatCurrency, formatDateTime, RiskBadge } from "../components/RiskBadge.jsx";
import { RiskGauge } from "../components/Visualizations.jsx";

export function TransactionDetailPage({ transactionId, navigate, notify, onOpenNetwork }) {
  const [tx, setTx] = useState(null);
  const [loading, setLoading] = useState(true);
  const [scoring, setScoring] = useState(false);
  const [explanation, setExplanation] = useState(null);
  const [expLoading, setExpLoading] = useState(false);
  const [expError, setExpError] = useState("");

  async function load() {
    setLoading(true);
    try {
      const data = await getTransaction(transactionId);
      setTx(data);
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, [transactionId]);

  async function handleRunGnn() {
    setScoring(true);
    try {
      await assessTransactionWithGnn(transactionId);
      notify("GNN risk assessment completed", "success");
      load();
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setScoring(false);
    }
  }

  async function handleRunGat() {
    if (!tx) return;
    setExpLoading(true);
    setExpError("");
    try {
      const res = await getGatTransactionExplanation(tx.transaction_ref);
      setExplanation(res);
    } catch (err) {
      setExpError(err.message);
    } finally {
      setExpLoading(false);
    }
  }

  async function handleCreateCase() {
    if (!tx) return;
    try {
      const created = await createCase({
        title: `Investigate ${tx.transaction_ref} (${tx.transaction_type})`,
        priority: latest?.risk_level === "HIGH" ? "HIGH" : "MEDIUM",
        transaction_id: tx.id,
        account_ref: tx.sender_account,
        evidence_summary: latest
          ? `${latest.model_name} scored ${(latest.risk_score * 100).toFixed(1)}% (${latest.risk_level}).`
          : "Manual transaction escalation.",
      });
      notify(`Created case ${created.case_ref}`, "success");
      navigate(`/cases/${created.id}`);
    } catch (err) {
      notify(err.message, "error");
    }
  }

  if (loading) return <div className="panel"><div className="shimmer-block" /></div>;
  if (!tx) return <div className="panel">Transaction not found.</div>;

  const latest = tx.risk_assessments?.[0];

  return (
    <div className="page-stack fade-in-up">
      <div className="page-header">
        <div>
          <button type="button" className="back-link" onClick={() => navigate("/transactions")}>
            <ArrowLeft size={15} /> Back to Transactions
          </button>
          <h1 className="mono">{tx.transaction_ref}</h1>
          <p>
            {tx.transaction_type} · {formatCurrency(tx.amount)} · Recorded {formatDateTime(tx.created_at)}
          </p>
        </div>
        <div className="header-actions">
          <button
            type="button"
            className="btn-ghost"
            onClick={handleRunGnn}
            disabled={scoring || !tx.gnn_scoreable}
            title={tx.gnn_scoreable ? "Score with the trained GraphSAGE model" : "This transaction is outside the trained GNN graph"}
          >
            <Sparkles size={15} />
            {scoring ? "Scoring..." : tx.gnn_scoreable ? "Run GNN Score" : "Outside GNN Graph"}
          </button>
          {tx.sender_account && (
            <button
              type="button"
              className="btn-ghost"
              onClick={() => onOpenNetwork(tx.sender_account)}
            >
              <Network size={15} /> Inspect Graph
            </button>
          )}
          <button type="button" className="btn-primary" onClick={handleCreateCase}>
            <FolderPlus size={15} /> Open Case
          </button>
        </div>
      </div>

      <div className="grid-2-col">
        <div className="panel detail-card">
          <span className="kicker">TRANSACTION METADATA</span>
          <div className="kv-grid">
            <div><label>Sender Account</label>
              {tx.sender_account ? (
                <button type="button" className="link-btn mono" onClick={() => navigate(`/accounts/${tx.sender_account}`)}>
                  {tx.sender_account}
                </button>
              ) : "—"}
            </div>
            <div><label>Receiver Account</label>
              {tx.receiver_account ? (
                <button type="button" className="link-btn mono" onClick={() => navigate(`/accounts/${tx.receiver_account}`)}>
                  {tx.receiver_account}
                </button>
              ) : "—"}
            </div>
            <div><label>Amount</label><strong className="mono">{formatCurrency(tx.amount)}</strong></div>
            <div><label>Time Step</label><strong className="mono">{tx.transaction_step ?? "—"}</strong></div>
            <div><label>Ground Truth Label</label>
              {tx.is_fraud === true ? <RiskBadge level="FRAUD" /> : tx.is_fraud === false ? <RiskBadge level="GENUINE" /> : "Unlabelled"}
            </div>
          </div>
        </div>

        <div className="panel gauge-card">
          <RiskGauge
            score={latest?.risk_score ?? 0}
            label={latest ? `${latest.model_name} ${latest.model_version}` : "Not scored yet"}
          />
          <div className="gauge-side">
            <span className="kicker">RISK ENGINE VERDICT</span>
            <h3>{latest ? `${latest.risk_level} RISK BAND` : "Pending GNN Assessment"}</h3>
            <p className="muted-text">
              {!tx.gnn_scoreable
                ? "This transaction is present in the full ledger but outside the 100,000-row graph used by the current GraphSAGE checkpoint. It cannot be GNN-scored until the graph/model is expanded."
                : latest?.explanation || "Click 'Run GNN Score' to evaluate this transaction with the trained GraphSAGE model."}
            </p>
          </div>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head">
          <div>
            <span className="kicker">EXPLAINABLE AI</span>
            <h3>GAT Neighborhood Attention</h3>
          </div>
          <button type="button" className="btn-ghost" onClick={handleRunGat} disabled={expLoading}>
            <Sparkles size={15} /> {expLoading ? "Analyzing..." : "Load GAT Explanation"}
          </button>
        </div>
        <ExplanationPanel explanation={explanation} loading={expLoading} error={expError} />
      </div>
    </div>
  );
}
