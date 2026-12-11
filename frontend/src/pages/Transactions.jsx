import { useEffect, useState } from "react";
import { ArrowRight, Play, Plus, Search, Sparkles } from "lucide-react";
import {
  assessTransactionWithGnn,
  createTransaction,
  listTransactions,
} from "../api.js";
import { formatCurrency, formatDateTime, RiskBadge } from "../components/RiskBadge.jsx";

export function TransactionsPage({ navigate, notify }) {
  const [rows, setRows] = useState([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState("");
  const [txType, setTxType] = useState("");
  const [fraudFilter, setFraudFilter] = useState("");
  const [graphFilter, setGraphFilter] = useState("true");
  const [assessmentFilter, setAssessmentFilter] = useState("true");
  const [scoringId, setScoringId] = useState(null);
  const [showCreate, setShowCreate] = useState(false);

  const [newTx, setNewTx] = useState({
    transaction_ref: `TXN-DEMO-${Math.floor(1000 + Math.random() * 9000)}`,
    transaction_type: "TRANSFER",
    amount: "185000",
    sender_account: "C100001",
    receiver_account: "C200002",
    transaction_step: "14",
  });

  async function load() {
    setLoading(true);
    try {
      const searching = Boolean(search.trim());
      const data = await listTransactions({
        limit: 80,
        transactionType: txType,
        isFraud: fraudFilter === "" ? "" : fraudFilter === "true",
        // Search should always be able to find an outside-graph ledger row,
        // even while the default view is limited to scored GNN records.
        gnnScoreable: searching || graphFilter === "" ? "" : graphFilter === "true",
        hasAssessment: searching || assessmentFilter === "" ? "" : assessmentFilter === "true",
        search,
      });
      setRows(data);
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, [txType, fraudFilter, graphFilter, assessmentFilter]);

  async function handleScoreGnn(e, txId) {
    e.stopPropagation();
    setScoringId(txId);
    try {
      const assessment = await assessTransactionWithGnn(txId);
      notify(`GNN scored transaction: ${assessment.risk_level} (${(assessment.risk_score * 100).toFixed(1)}%)`, "success");
      load();
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setScoringId(null);
    }
  }

  async function handleCreate(e) {
    e.preventDefault();
    try {
      const created = await createTransaction({
        ...newTx,
        amount: Number(newTx.amount),
        transaction_step: Number(newTx.transaction_step) || 1,
      });
      notify(`Transaction ${created.transaction_ref} recorded`, "success");
      setShowCreate(false);
      load();
    } catch (err) {
      notify(err.message, "error");
    }
  }

  return (
    <div className="page-stack fade-in-up">
      <div className="page-header">
        <div>
          <span className="kicker">TRANSACTION LEDGER</span>
          <h1>Transactions & Risk Scoring</h1>
          <p>
            Browse all 6.36M PaySim transactions. This view starts with saved
            scores from the 100K GNN graph sample. Search can still find any
            ledger row; transactions outside that graph cannot be scored by the
            current checkpoint.
          </p>
        </div>
        <button type="button" className="btn-primary" onClick={() => setShowCreate(true)}>
          <Plus size={15} /> Record Transaction
        </button>
      </div>

      <div className="filter-bar">
        <div className="search-box">
          <Search size={15} />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && load()}
            placeholder="Search by ref or account ID prefix..."
          />
        </div>
        <select className="fg-select" value={txType} onChange={(e) => setTxType(e.target.value)}>
          <option value="">All Types</option>
          <option value="TRANSFER">TRANSFER</option>
          <option value="CASH_OUT">CASH_OUT</option>
          <option value="PAYMENT">PAYMENT</option>
          <option value="CASH_IN">CASH_IN</option>
          <option value="DEBIT">DEBIT</option>
        </select>
        <select className="fg-select" value={fraudFilter} onChange={(e) => setFraudFilter(e.target.value)}>
          <option value="">All Labels</option>
          <option value="true">Fraud Labelled</option>
          <option value="false">Genuine Labelled</option>
        </select>
        <select className="fg-select" value={graphFilter} onChange={(e) => setGraphFilter(e.target.value)}>
          <option value="">All Model Coverage</option>
          <option value="true">GNN Scoreable</option>
          <option value="false">Outside GNN Graph</option>
        </select>
        <select className="fg-select" value={assessmentFilter} onChange={(e) => setAssessmentFilter(e.target.value)}>
          <option value="">All Assessment Statuses</option>
          <option value="true">Has GNN Assessment</option>
          <option value="false">No GNN Assessment</option>
        </select>
        <button type="button" className="btn-ghost" onClick={load}>
          Apply
        </button>
      </div>

      {(graphFilter !== "true" || rows.some((tx) => !tx.gnn_scoreable)) && (
        <div className="inline-alert warn" role="status">
          The current GraphSAGE model covers 100,000 transactions. Rows marked
          “Outside model graph” are in the full ledger but cannot receive a GNN
          score from this checkpoint.
        </div>
      )}

      <div className="panel table-panel">
        <table className="fg-table">
          <thead>
            <tr>
              <th>Reference</th>
              <th>Type</th>
              <th>Amount</th>
              <th>Sender → Receiver</th>
              <th>Latest GNN Risk</th>
              <th>Label</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {loading ? (
              <tr><td colSpan="7" className="table-empty">Loading transactions...</td></tr>
            ) : rows.length === 0 ? (
              <tr><td colSpan="7" className="table-empty">No transactions match your filters.</td></tr>
            ) : (
              rows.map((tx) => {
                const latest = tx.risk_assessments?.[0];
                return (
                  <tr
                    key={tx.id}
                    className="clickable-row"
                    onClick={() => navigate(`/transactions/${tx.id}`)}
                  >
                    <td>
                      <strong className="mono">{tx.transaction_ref}</strong>
                      <small className="sub-line">{formatDateTime(tx.created_at)}</small>
                    </td>
                    <td><span className="type-chip">{tx.transaction_type}</span></td>
                    <td className="mono">{formatCurrency(tx.amount)}</td>
                    <td className="mono">
                      {tx.sender_account || "—"} → {tx.receiver_account || "—"}
                    </td>
                    <td>
                      {latest ? (
                        <>
                          <div className="risk-cell">
                            <RiskBadge level={latest.risk_level} size="sm" />
                            <span className="mono">{(latest.risk_score * 100).toFixed(1)}%</span>
                          </div>
                          <small className="sub-line">
                            {latest.model_version === "v1-in-sample"
                              ? "Training score · in-sample"
                              : latest.model_version === "v1-validation"
                                ? "Validation-period score"
                                : latest.model_version === "v1-holdout"
                                  ? "Held-out test score"
                                  : latest.model_name}
                          </small>
                        </>
                      ) : (
                        <span className="muted-text">Unscored</span>
                      )}
                    </td>
                    <td>
                      {tx.is_fraud === true ? (
                        <RiskBadge level="FRAUD" size="sm" />
                      ) : tx.is_fraud === false ? (
                        <RiskBadge level="GENUINE" size="sm" />
                      ) : (
                        <span className="muted-text">—</span>
                      )}
                    </td>
                    <td>
                      <div className="row-actions">
                        <button
                          type="button"
                          className="btn-mini"
                          disabled={scoringId !== null || !tx.gnn_scoreable}
                          onClick={(e) => handleScoreGnn(e, tx.id)}
                          title={tx.gnn_scoreable ? "Run GraphSAGE risk score" : "This transaction is outside the trained inference graph"}
                        >
                          <Sparkles size={13} />
                          {scoringId === tx.id ? "Scoring..." : tx.gnn_scoreable ? "Score GNN" : "Outside model graph"}
                        </button>
                        <ArrowRight size={15} className="row-arrow" />
                      </div>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {showCreate && (
        <div className="modal-backdrop" onClick={() => setShowCreate(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <h3>Record New Transaction</h3>
            <form onSubmit={handleCreate} className="form-grid">
              <label className="fg-field">
                <span>Transaction Ref</span>
                <input
                  value={newTx.transaction_ref}
                  onChange={(e) => setNewTx({ ...newTx, transaction_ref: e.target.value })}
                  required
                />
              </label>
              <label className="fg-field">
                <span>Type</span>
                <select
                  className="fg-select"
                  value={newTx.transaction_type}
                  onChange={(e) => setNewTx({ ...newTx, transaction_type: e.target.value })}
                >
                  <option value="TRANSFER">TRANSFER</option>
                  <option value="CASH_OUT">CASH_OUT</option>
                  <option value="PAYMENT">PAYMENT</option>
                  <option value="CASH_IN">CASH_IN</option>
                </select>
              </label>
              <label className="fg-field">
                <span>Amount ($)</span>
                <input
                  type="number"
                  step="0.01"
                  value={newTx.amount}
                  onChange={(e) => setNewTx({ ...newTx, amount: e.target.value })}
                  required
                />
              </label>
              <label className="fg-field">
                <span>Sender Account</span>
                <input
                  value={newTx.sender_account}
                  onChange={(e) => setNewTx({ ...newTx, sender_account: e.target.value })}
                />
              </label>
              <label className="fg-field">
                <span>Receiver Account</span>
                <input
                  value={newTx.receiver_account}
                  onChange={(e) => setNewTx({ ...newTx, receiver_account: e.target.value })}
                />
              </label>
              <div className="modal-actions">
                <button type="button" className="btn-ghost" onClick={() => setShowCreate(false)}>Cancel</button>
                <button type="submit" className="btn-primary"><Play size={14} /> Create</button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
