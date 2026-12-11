import { useEffect, useState } from "react";
import { Download, FileText, Printer } from "lucide-react";
import { getCaseReport, listReports } from "../api.js";
import { formatCurrency, formatDateTime, RiskBadge } from "../components/RiskBadge.jsx";

export function ReportsPage({ selectedCaseId, navigate, notify }) {
  const [cases, setCases] = useState([]);
  const [report, setReport] = useState(null);
  const [loadingList, setLoadingList] = useState(true);
  const [loadingReport, setLoadingReport] = useState(false);

  useEffect(() => {
    setLoadingList(true);
    listReports(50)
      .then((data) => {
        setCases(data);
        if (!selectedCaseId && data.length > 0) {
          loadReport(data[0].id);
        }
      })
      .catch((err) => notify(err.message, "error"))
      .finally(() => setLoadingList(false));
  }, []);

  useEffect(() => {
    if (selectedCaseId) {
      loadReport(selectedCaseId);
    }
  }, [selectedCaseId]);

  async function loadReport(caseId) {
    setLoadingReport(true);
    try {
      setReport(await getCaseReport(caseId));
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setLoadingReport(false);
    }
  }

  function downloadJson() {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${report.report_ref}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function downloadMarkdown() {
    if (!report) return;
    const lines = [
      `# FinGraph Investigation Report: ${report.report_ref}`,
      `- **Generated:** ${report.generated_at}`,
      `- **Case Ref:** ${report.case.case_ref}`,
      `- **Title:** ${report.case.title}`,
      `- **Decision:** ${report.decision_summary.decision}`,
      `- **Transaction:** ${report.transaction?.transaction_ref || "N/A"} (${report.transaction?.amount ?? "N/A"})`,
      `- **GNN Risk:** ${report.latest_assessment ? `${(report.latest_assessment.risk_score * 100).toFixed(1)}% (${report.latest_assessment.risk_level})` : "N/A"}`,
      "",
      "## Reasoning",
      ...report.reasoning.map((r) => `- ${r}`),
      "",
      "## Connected Accounts",
      ...report.connected_accounts.map((a) => `- \`${a}\``),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${report.report_ref}.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="page-stack fade-in-up">
      <div className="page-header no-print">
        <div>
          <span className="kicker">COMPLIANCE & AUDIT</span>
          <h1>Investigation Reports</h1>
          <p>Structured fraud case dossiers ready for compliance review, JSON export, or PDF print.</p>
        </div>
        {report && (
          <div className="header-actions">
            <button type="button" className="btn-ghost" onClick={downloadJson}>
              <Download size={15} /> JSON
            </button>
            <button type="button" className="btn-ghost" onClick={downloadMarkdown}>
              <FileText size={15} /> Markdown
            </button>
            <button type="button" className="btn-primary" onClick={() => window.print()}>
              <Printer size={15} /> Print / PDF
            </button>
          </div>
        )}
      </div>

      <div className="reports-layout">
        <aside className="panel report-sidebar no-print">
          <span className="kicker">CASE DOSSIERS</span>
          {loadingList ? (
            <div className="shimmer-block" />
          ) : cases.length === 0 ? (
            <p className="muted-text">No cases available for reporting yet.</p>
          ) : (
            <div className="report-list">
              {cases.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  className={`report-list-item ${report?.case?.id === c.id ? "active" : ""}`}
                  onClick={() => {
                    navigate(`/reports/${c.id}`);
                    loadReport(c.id);
                  }}
                >
                  <div className="report-list-top">
                    <span className="mono">{c.case_ref}</span>
                    <RiskBadge level={c.decision} size="sm" />
                  </div>
                  <strong>{c.title}</strong>
                </button>
              ))}
            </div>
          )}
        </aside>

        <section className="panel report-sheet">
          {loadingReport ? (
            <div className="shimmer-block" />
          ) : !report ? (
            <div className="empty-stage">
              <FileText size={32} />
              <h3>Select a case to preview its structured report</h3>
            </div>
          ) : (
            <div className="report-doc">
              <div className="report-doc-head">
                <div>
                  <span className="kicker">FINGRAPH COMPLIANCE DOSSIER</span>
                  <h2 className="mono">{report.report_ref}</h2>
                  <p>Generated {formatDateTime(report.generated_at)}</p>
                </div>
                <RiskBadge level={report.decision_summary.decision} />
              </div>

              <div className="report-grid">
                <div><label>Case Reference</label><strong className="mono">{report.case.case_ref}</strong></div>
                <div><label>Status / Priority</label><strong>{report.case.status} · {report.case.priority}</strong></div>
                <div><label>Investigator</label><strong>{report.case.assigned_to || "Unassigned"}</strong></div>
                <div><label>Decision Date</label><strong>{formatDateTime(report.decision_summary.decided_at)}</strong></div>
              </div>

              {report.transaction && (
                <div className="report-section">
                  <h4>Transaction & Risk Score</h4>
                  <div className="report-grid">
                    <div><label>Transaction Ref</label><strong className="mono">{report.transaction.transaction_ref}</strong></div>
                    <div><label>Type & Amount</label><strong className="mono">{report.transaction.transaction_type} · {formatCurrency(report.transaction.amount)}</strong></div>
                    <div><label>Fraud Probability</label><strong className="mono">{report.latest_assessment ? `${(report.latest_assessment.risk_score * 100).toFixed(1)}%` : "Unscored"}</strong></div>
                    <div><label>Risk Band</label>{report.latest_assessment ? <RiskBadge level={report.latest_assessment.risk_level} size="sm" /> : "—"}</div>
                  </div>
                </div>
              )}

              <div className="report-section">
                <h4>Explainable AI & Investigative Reasoning</h4>
                <ul className="report-bullets">
                  {report.reasoning.map((line, i) => (
                    <li key={i}>{line}</li>
                  ))}
                </ul>
              </div>

              <div className="report-section">
                <h4>Connected Accounts ({report.connected_accounts.length})</h4>
                <div className="chip-cloud">
                  {report.connected_accounts.length > 0 ? (
                    report.connected_accounts.map((acc) => (
                      <span className="entity-chip mono" key={acc}>{acc}</span>
                    ))
                  ) : (
                    <span className="muted-text">None recorded.</span>
                  )}
                </div>
              </div>

              {report.suspicious_entities.length > 0 && (
                <div className="report-section">
                  <h4>Suspicious Devices, IPs & Sessions</h4>
                  <div className="chip-cloud">
                    {report.suspicious_entities.map((ent, idx) => (
                      <span className="entity-chip warn mono" key={idx}>
                        {ent.entity_type}: {ent.entity_id}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {(report.case.notes || report.decision_summary.decision_reason) && (
                <div className="report-section">
                  <h4>Investigator Notes & Decision Rationale</h4>
                  {report.decision_summary.decision_reason && (
                    <p><strong>Decision Reason:</strong> {report.decision_summary.decision_reason}</p>
                  )}
                  {report.case.notes && <p>{report.case.notes}</p>}
                </div>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
