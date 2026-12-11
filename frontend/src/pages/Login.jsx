import { useState } from "react";
import { Activity, ArrowRight, Lock, ShieldCheck, User } from "lucide-react";
import { loginUser } from "../api.js";

export function LoginPage({ onLoginSuccess }) {
  const [username, setUsername] = useState("analyst.utkarsh");
  const [password, setPassword] = useState("fingraph-ops");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function handleSubmit(e) {
    e.preventDefault();
    setLoading(true);
    setError("");
    try {
      const res = await loginUser(username, password);
      onLoginSuccess(res.user);
    } catch (err) {
      // Allow offline demo sign-in if API isn't started yet
      setError(err.message);
      onLoginSuccess({
        username: username || "analyst",
        display_name: "Risk Investigator",
        role: "Senior Fraud Investigator",
        workspace: "PaySim Production",
      });
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="login-shell">
      <div className="login-grid-bg" aria-hidden="true" />
      <div className="login-card fade-in-up">
        <div className="login-brand">
          <div className="brand-orb">
            <Activity size={24} strokeWidth={2.4} />
          </div>
          <div>
            <h1>FinGraph</h1>
            <span>INTELLIGENT FRAUD & GRAPH OPERATIONS</span>
          </div>
        </div>

        <p className="login-lead">
          Sign in to the investigation command center to inspect GNN risk scores, trace laundering chains, and manage fraud cases.
        </p>

        {error && <div className="inline-alert warn">{error}</div>}

        <form onSubmit={handleSubmit} className="login-form">
          <label className="fg-field">
            <span>Investigator ID</span>
            <div className="input-icon-wrap">
              <User size={16} />
              <input
                type="text"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="analyst.id"
                required
              />
            </div>
          </label>

          <label className="fg-field">
            <span>Access Key</span>
            <div className="input-icon-wrap">
              <Lock size={16} />
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••"
              />
            </div>
          </label>

          <button type="submit" className="btn-primary full" disabled={loading}>
            <span>{loading ? "Authenticating..." : "Enter Command Center"}</span>
            <ArrowRight size={16} />
          </button>
        </form>

        <div className="login-footer">
          <ShieldCheck size={15} />
          <span>GraphSAGE + GAT · Neo4j + PostgreSQL · PaySim Dataset</span>
        </div>
      </div>
    </div>
  );
}
