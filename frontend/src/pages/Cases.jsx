import { useEffect, useState } from "react";
import { ArrowRight, FolderKanban, LayoutGrid, List, Plus, Search } from "lucide-react";
import { createCase, listCases } from "../api.js";
import { formatDateTime, RiskBadge } from "../components/RiskBadge.jsx";

export function CasesPage({ navigate, notify, onSummaryChange }) {
  const [cases, setCases] = useState([]);
  const [loading, setLoading] = useState(true);
  const [viewMode, setViewMode] = useState("table");
  const [statusFilter, setStatusFilter] = useState("");
  const [search, setSearch] = useState("");
  const [showCreate, setShowCreate] = useState(false);

  const [form, setForm] = useState({
    title: "",
    priority: "HIGH",
    assigned_to: "Analyst Utkarsh",
    account_ref: "",
    evidence_summary: "",
  });

  async function load() {
    setLoading(true);
    try {
      setCases(await listCases({ status: statusFilter, search, limit: 100 }));
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, [statusFilter]);

  async function handleCreate(e) {
    e.preventDefault();
    try {
      const created = await createCase({
        title: form.title,
        priority: form.priority,
        assigned_to: form.assigned_to || null,
        account_ref: form.account_ref || null,
        evidence_summary: form.evidence_summary || null,
      });
      notify(`Case ${created.case_ref} created`, "success");
      setShowCreate(false);
      setForm({ title: "", priority: "HIGH", assigned_to: "Analyst Utkarsh", account_ref: "", evidence_summary: "" });
      onSummaryChange?.();
      navigate(`/cases/${created.id}`);
    } catch (err) {
      notify(err.message, "error");
    }
  }

  const columns = ["OPEN", "INVESTIGATING", "RESOLVED", "CLOSED"];

  return (
    <div className="page-stack fade-in-up">
      <div className="page-header">
        <div>
          <span className="kicker">CASE MANAGEMENT</span>
          <h1>Investigation Cases</h1>
          <p>Closed-loop fraud investigation workflow from alert triage through final decision and compliance reporting.</p>
        </div>
        <div className="header-actions">
          <div className="tab-switch">
            <button
              type="button"
              className={`tab-btn ${viewMode === "table" ? "active" : ""}`}
              onClick={() => setViewMode("table")}
            >
              <List size={15} /> Table
            </button>
            <button
              type="button"
              className={`tab-btn ${viewMode === "kanban" ? "active" : ""}`}
              onClick={() => setViewMode("kanban")}
            >
              <LayoutGrid size={15} /> Board
            </button>
          </div>
          <button type="button" className="btn-primary" onClick={() => setShowCreate(true)}>
            <Plus size={15} /> New Case
          </button>
        </div>
      </div>

      <div className="filter-bar">
        <div className="search-box">
          <Search size={15} />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && load()}
            placeholder="Search case ref, title, account, or assignee..."
          />
        </div>
        <select className="fg-select" value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
          <option value="">All Statuses</option>
          {columns.map((s) => (
            <option key={s} value={s}>{s}</option>
          ))}
        </select>
        <button type="button" className="btn-ghost" onClick={load}>Filter</button>
      </div>

      {viewMode === "table" ? (
        <div className="panel table-panel">
          <table className="fg-table">
            <thead>
              <tr>
                <th>Case Ref</th>
                <th>Title</th>
                <th>Priority</th>
                <th>Status</th>
                <th>Decision</th>
                <th>Assignee</th>
                <th>Updated</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {loading ? (
                <tr><td colSpan="8" className="table-empty">Loading cases...</td></tr>
              ) : cases.length === 0 ? (
                <tr><td colSpan="8" className="table-empty">No investigation cases yet. Create one or escalate an alert.</td></tr>
              ) : (
                cases.map((c) => (
                  <tr key={c.id} className="clickable-row" onClick={() => navigate(`/cases/${c.id}`)}>
                    <td className="mono"><strong>{c.case_ref}</strong></td>
                    <td>
                      <strong>{c.title}</strong>
                      {c.account_ref && <small className="sub-line mono">Account: {c.account_ref}</small>}
                    </td>
                    <td><RiskBadge level={c.priority} size="sm" /></td>
                    <td><RiskBadge level={c.status} size="sm" /></td>
                    <td><RiskBadge level={c.decision} size="sm" /></td>
                    <td>{c.assigned_to || "Unassigned"}</td>
                    <td className="mono">{formatDateTime(c.updated_at)}</td>
                    <td><ArrowRight size={15} className="row-arrow" /></td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="kanban-grid">
          {columns.map((col) => {
            const colCases = cases.filter((c) => c.status === col);
            return (
              <div className="kanban-col" key={col}>
                <div className="kanban-col-head">
                  <RiskBadge level={col} size="sm" />
                  <span className="mono">{colCases.length}</span>
                </div>
                <div className="kanban-cards">
                  {colCases.map((c) => (
                    <div
                      key={c.id}
                      className="kanban-card"
                      onClick={() => navigate(`/cases/${c.id}`)}
                    >
                      <div className="kanban-card-top">
                        <span className="mono">{c.case_ref}</span>
                        <RiskBadge level={c.priority} size="sm" />
                      </div>
                      <h4>{c.title}</h4>
                      <div className="kanban-card-foot">
                        <span>{c.assigned_to || "Unassigned"}</span>
                        <RiskBadge level={c.decision} size="sm" />
                      </div>
                    </div>
                  ))}
                  {colCases.length === 0 && (
                    <div className="kanban-empty">
                      <FolderKanban size={16} />
                      <span>Empty</span>
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {showCreate && (
        <div className="modal-backdrop" onClick={() => setShowCreate(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <h3>Open Investigation Case</h3>
            <form onSubmit={handleCreate} className="form-grid">
              <label className="fg-field">
                <span>Case Title</span>
                <input
                  value={form.title}
                  onChange={(e) => setForm({ ...form, title: e.target.value })}
                  placeholder="e.g., Mule Ring Cluster C1001"
                  required
                />
              </label>
              <label className="fg-field">
                <span>Priority</span>
                <select
                  className="fg-select"
                  value={form.priority}
                  onChange={(e) => setForm({ ...form, priority: e.target.value })}
                >
                  <option value="CRITICAL">CRITICAL</option>
                  <option value="HIGH">HIGH</option>
                  <option value="MEDIUM">MEDIUM</option>
                  <option value="LOW">LOW</option>
                </select>
              </label>
              <label className="fg-field">
                <span>Assigned Investigator</span>
                <input
                  value={form.assigned_to}
                  onChange={(e) => setForm({ ...form, assigned_to: e.target.value })}
                />
              </label>
              <label className="fg-field">
                <span>Account Ref (optional)</span>
                <input
                  value={form.account_ref}
                  onChange={(e) => setForm({ ...form, account_ref: e.target.value })}
                  placeholder="C123456"
                />
              </label>
              <label className="fg-field">
                <span>Initial Evidence Summary</span>
                <textarea
                  rows="3"
                  value={form.evidence_summary}
                  onChange={(e) => setForm({ ...form, evidence_summary: e.target.value })}
                  placeholder="Shared device / anomalous transfer chain..."
                />
              </label>
              <div className="modal-actions">
                <button type="button" className="btn-ghost" onClick={() => setShowCreate(false)}>Cancel</button>
                <button type="submit" className="btn-primary">Create Case</button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
