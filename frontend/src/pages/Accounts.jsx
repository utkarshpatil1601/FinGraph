import { useEffect, useState } from "react";
import { ArrowRight, Search, Users } from "lucide-react";
import { listAccounts } from "../api.js";
import { formatCurrency, formatNumber, RiskBadge } from "../components/RiskBadge.jsx";

export function AccountsPage({ navigate, notify }) {
  const [accounts, setAccounts] = useState([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState("");

  async function load() {
    setLoading(true);
    try {
      setAccounts(await listAccounts({ search, limit: 80 }));
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, []);

  return (
    <div className="page-stack fade-in-up">
      <div className="page-header">
        <div>
          <span className="kicker">ENTITY INTELLIGENCE</span>
          <h1>Accounts Directory</h1>
          <p>Aggregated account activity, fraud involvement, and network-level risk profiling.</p>
        </div>
        <div className="pill-stat">
          <Users size={15} />
          <span>{accounts.length} active profiles</span>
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
            placeholder="Search account ID (e.g., C123456)..."
          />
        </div>
        <button type="button" className="btn-ghost" onClick={load}>
          Search
        </button>
      </div>

      <div className="panel table-panel">
        <table className="fg-table">
          <thead>
            <tr>
              <th>Account ID</th>
              <th>Sent</th>
              <th>Received</th>
              <th>Sent Volume</th>
              <th>Received Volume</th>
              <th>Fraud Flags</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {loading ? (
              <tr><td colSpan="7" className="table-empty">Loading accounts...</td></tr>
            ) : accounts.length === 0 ? (
              <tr><td colSpan="7" className="table-empty">No accounts found.</td></tr>
            ) : (
              accounts.map((acc) => (
                <tr
                  key={acc.account_ref}
                  className="clickable-row"
                  onClick={() => navigate(`/accounts/${acc.account_ref}`)}
                >
                  <td className="mono"><strong>{acc.account_ref}</strong></td>
                  <td className="mono">{formatNumber(acc.sent_count)}</td>
                  <td className="mono">{formatNumber(acc.received_count)}</td>
                  <td className="mono">{formatCurrency(acc.total_sent_amount)}</td>
                  <td className="mono">{formatCurrency(acc.total_received_amount)}</td>
                  <td>
                    {acc.fraud_tx_count > 0 ? (
                      <RiskBadge level="HIGH" size="sm" />
                    ) : (
                      <RiskBadge level="LOW" size="sm" />
                    )}
                  </td>
                  <td><ArrowRight size={15} className="row-arrow" /></td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
