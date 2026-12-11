import { useEffect, useState } from "react";
import { ArrowLeft, CheckCircle2, FileText, Network, Save, ShieldAlert } from "lucide-react";
import { getCaseDetail, updateCase } from "../api.js";
import { formatCurrency, formatDateTime, RiskBadge } from "../components/RiskBadge.jsx";
import { RiskGauge } from "../components/Visualizations.jsx";

export function CaseDetailPage({ caseId, navigate, notify, onSummaryChange, onOpenNetwork }) {
  const [item, setItem] = useState(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);

  const [status, setStatus] = useState("OPEN");
  const [priority, setPriority] = useState("MEDIUM");
  const [assignedTo, setAssignedTo] = useState("");
  const [evidence, setEvidence] = useState("");
  const [notes, setNotes] = useState("");
  const [decisionReason, setDecisionReason] = useState("");

  async function load() {
    setLoading(true);
    try {
      const data = await getCaseDetail(caseId);
      setItem(data);
      setStatus(data.status);
      setPriority(data.priority);
      setAssignedTo(data.assigned_to || "");
      setEvidence(data.evidence_summary || "");
      setNotes(data.notes || "");
      setDecisionReason(data.decision_reason || "");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, [caseId]);

  async function handleSave(extra = {}) {
    setSaving(true);
    try {
      const updated = await updateCase(caseId, {
        status,
        priority,
        assigned_to: assignedTo || null,
        evidence_summary: evidence || null,
        notes: notes || null,
        decision_reason: decisionReason || null,
        ...extra,
      });
      setItem(updated);
      setStatus(updated.status);
      notify("Case updated", "success");
      onSummaryChange?.();
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setSaving(false);
    }
  }

  if (loading) return <div className="panel"><div className="shimmer-block" /></div>;
  if (!item) return <div className="panel">Case not found.</div>;

  const tx = item.transaction;
  const latestAssessment = tx?.risk_assessments?.[0];
  const steps = [
    { label: "Alert / Intake", done: true },
    { label: "Investigating", done: ["INVESTIGATING", "RESOLVED", "CLOSED"].includes(item.status) },
    { label: "Decision", done: item.decision !== "PENDING" },
    { label: "Report Ready", done: item.decision !== "PENDING" },
  ];

  return (
    <div className="page-stack fade-in-up">
      <div className="page-header">
        <div>
          <button type="button" className="back-link" onClick={() => navigate("/cases")}>
            <ArrowLeft size={15} /> Back to Cases
          </button>
          <div className="title-with-badge">
            <h1 className="mono">{item.case_ref}</h1>
            <RiskBadge level={item.status} />
            <RiskBadge level={item.decision} />
          </div>
          <p>{item.title} · Updated {formatDateTime(item.updated_at)}</p>
        </div>
        <div className="header-actions">
          {item.account_ref && (
            <button type="button" className="btn-ghost" onClick={() => onOpenNetwork(item.account_ref)}>
              <Network size={15} /> Inspect Network
            </button>
          )}
          <button type="button" className="btn-primary" onClick={() => navigate(`/reports/${item.id}`)}>
            <FileText size={15} /> Generate Report
          </button>
        </div>
      </div>

      {/* Workflow Stepper */}
      <div className="panel stepper-panel">
        {steps.map((st, idx) => (
          <div className={`step-node ${st.done ? "done" : ""}`} key={st.label}>
            <span className="step-num">{st.done ? <CheckCircle2 size={15} /> : idx + 1}</span>
            <span>{st.label}</span>
          </div>
        ))}
      </div>

      <div className="grid-2-col">
        {/* Left: Investigation Controls & Notes */}
        <div className="panel form-stack">
          <span className="kicker">INVESTIGATION WORKBENCH</span>
          <div className="form-row-2">
            <label className="fg-field">
              <span>Case Status</span>
              <select className="fg-select" value={status} onChange={(e) => setStatus(e.target.value)}>
                <option value="OPEN">OPEN</option>
                <option value="INVESTIGATING">INVESTIGATING</option>
                <option value="RESOLVED">RESOLVED</option>
                <option value="CLOSED">CLOSED</option>
              </select>
            </label>
            <label className="fg-field">
              <span>Priority</span>
              <select className="fg-select" value={priority} onChange={(e) => setPriority(e.target.value)}>
                <option value="CRITICAL">CRITICAL</option>
                <option value="HIGH">HIGH</option>
                <option value="MEDIUM">MEDIUM</option>
                <option value="LOW">LOW</option>
              </select>
            </label>
          </div>

          <label className="fg-field">
            <span>Assigned Investigator</span>
            <input value={assignedTo} onChange={(e) => setAssignedTo(e.target.value)} placeholder="Investigator name" />
          </label>

          <label className="fg-field">
            <span>Evidence Summary</span>
            <textarea
              rows="3"
              value={evidence}
              onChange={(e) => setEvidence(e.target.value)}
              placeholder="Summarize shared devices, IPs, money-flow hops, or GAT weights..."
            />
          </label>

          <label className="fg-field">
            <span>Investigator Notes</span>
            <textarea
              rows="4"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Detailed audit trail and findings..."
            />
          </label>

          <button type="button" className="btn-primary" onClick={() => handleSave()} disabled={saving}>
            <Save size={15} /> {saving ? "Saving..." : "Save Case Notes"}
          </button>
        </div>

        {/* Right: Linked Evidence & Final Decision */}
        <div className="page-stack">
          {tx && (
            <div className="panel gauge-card">
              <RiskGauge
                score={latestAssessment?.risk_score ?? 0}
                label={latestAssessment ? `${latestAssessment.model_name} Score` : "Unscored"}
                size={136}
              />
              <div className="gauge-side">
                <span className="kicker">LINKED TRANSACTION</span>
                <h4 className="mono">{tx.transaction_ref}</h4>
                <p className="mono">
                  {tx.transaction_type} · {formatCurrency(tx.amount)}
                </p>
                <p className="muted-text mono">
                  {tx.sender_account} → {tx.receiver_account}
                </p>
              </div>
            </div>
          )}

          <div className="panel form-stack">
            <span className="kicker">FINAL DECISION</span>
            <h3>Record Compliance Determination</h3>
            <label className="fg-field">
              <span>Decision Rationale</span>
              <textarea
                rows="3"
                value={decisionReason}
                onChange={(e) => setDecisionReason(e.target.value)}
                placeholder="Reason for marking FRAUD, GENUINE, or NEEDS_REVIEW..."
              />
            </label>
            <div className="decision-buttons">
              <button
                type="button"
                className="btn-decision danger"
                disabled={saving}
                onClick={() => handleSave({ decision: "FRAUD" })}
              >
                <ShieldAlert size={15} /> Confirm Fraud
              </button>
              <button
                type="button"
                className="btn-decision safe"
                disabled={saving}
                onClick={() => handleSave({ decision: "GENUINE" })}
              >
                <CheckCircle2 size={15} /> Mark Genuine
              </button>
              <button
                type="button"
                className="btn-decision warn"
                disabled={saving}
                onClick={() => handleSave({ decision: "NEEDS_REVIEW" })}
              >
                Needs Review
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
