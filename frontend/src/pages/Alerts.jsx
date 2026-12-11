import { useEffect, useState } from "react";
import { CheckCircle2, FolderPlus, ShieldAlert } from "lucide-react";
import { createCase, listAlerts, updateAlertStatus } from "../api.js";
import { formatDateTime, RiskBadge } from "../components/RiskBadge.jsx";

export function AlertsPage({ navigate, notify, onSummaryChange }) {
  const [alerts, setAlerts] = useState([]);
  const [loading, setLoading] = useState(true);
  const [statusFilter, setStatusFilter] = useState("");
  const [severityFilter, setSeverityFilter] = useState("");

  async function load() {
    setLoading(true);
    try {
      setAlerts(
        await listAlerts({
          status: statusFilter,
          severity: severityFilter,
          limit: 80,
        })
      );
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, [statusFilter, severityFilter]);

  async function handleStatusChange(alertId, status) {
    try {
      await updateAlertStatus(alertId, status);
      notify(`Alert #${alertId} marked ${status}`, "success");
      load();
      onSummaryChange?.();
    } catch (err) {
      notify(err.message, "error");
    }
  }

  async function handleEscalateToCase(alert) {
    try {
      const created = await createCase({
        title: `Case for Alert #${alert.id}: ${alert.title}`,
        priority: alert.severity === "CRITICAL" ? "CRITICAL" : alert.severity === "HIGH" ? "HIGH" : "MEDIUM",
        alert_id: alert.id,
        transaction_id: alert.transaction_id,
        evidence_summary: alert.description || "Escalated from automatic risk alert.",
      });
      notify(`Escalated to ${created.case_ref}`, "success");
      onSummaryChange?.();
      navigate(`/cases/${created.id}`);
    } catch (err) {
      notify(err.message, "error");
    }
  }

  return (
    <div className="page-stack fade-in-up">
      <div className="page-header">
        <div>
          <span className="kicker">ALERT TRIAGE QUEUE</span>
          <h1>Fraud Alerts</h1>
          <p>Review GNN-triggered high-risk alerts, update triage status, and escalate to formal investigation cases.</p>
        </div>
        <div className="pill-stat">
          <ShieldAlert size={15} />
          <span>{alerts.length} alerts loaded</span>
        </div>
      </div>

      <div className="filter-bar">
        <select className="fg-select" value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
          <option value="">All Statuses</option>
          <option value="OPEN">OPEN</option>
          <option value="INVESTIGATING">INVESTIGATING</option>
          <option value="RESOLVED">RESOLVED</option>
          <option value="DISMISSED">DISMISSED</option>
        </select>
        <select className="fg-select" value={severityFilter} onChange={(e) => setSeverityFilter(e.target.value)}>
          <option value="">All Severities</option>
          <option value="CRITICAL">CRITICAL</option>
          <option value="HIGH">HIGH</option>
          <option value="MEDIUM">MEDIUM</option>
          <option value="LOW">LOW</option>
        </select>
      </div>

      <div className="panel table-panel">
        <table className="fg-table">
          <thead>
            <tr>
              <th>Alert</th>
              <th>Severity</th>
              <th>Status</th>
              <th>Transaction</th>
              <th>Created</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {loading ? (
              <tr><td colSpan="6" className="table-empty">Loading alerts...</td></tr>
            ) : alerts.length === 0 ? (
              <tr><td colSpan="6" className="table-empty">No alerts match these filters.</td></tr>
            ) : (
              alerts.map((al) => (
                <tr key={al.id}>
                  <td>
                    <strong>{al.title}</strong>
                    <small className="sub-line">{al.description || "Automatic fraud risk alert"}</small>
                  </td>
                  <td><RiskBadge level={al.severity} size="sm" /></td>
                  <td><RiskBadge level={al.status} size="sm" /></td>
                  <td>
                    <button
                      type="button"
                      className="link-btn mono"
                      onClick={() => navigate(`/transactions/${al.transaction_id}`)}
                    >
                      TX #{al.transaction_id}
                    </button>
                  </td>
                  <td className="mono">{formatDateTime(al.created_at)}</td>
                  <td>
                    <div className="row-actions">
                      {al.status === "OPEN" && (
                        <button
                          type="button"
                          className="btn-mini"
                          onClick={() => handleEscalateToCase(al)}
                        >
                          <FolderPlus size={13} /> Escalate to Case
                        </button>
                      )}
                      {al.status !== "DISMISSED" && al.status !== "RESOLVED" && (
                        <button
                          type="button"
                          className="btn-mini ghost"
                          onClick={() => handleStatusChange(al.id, "DISMISSED")}
                        >
                          <CheckCircle2 size={13} /> Dismiss
                        </button>
                      )}
                    </div>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
