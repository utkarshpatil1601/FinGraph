import { useEffect, useState } from "react";
import { Cpu, Database, Moon, RefreshCw, ShieldCheck, Sun } from "lucide-react";
import { getDatabaseHealth } from "../api.js";
import { RiskBadge } from "../components/RiskBadge.jsx";

export function SettingsPage({ theme, onToggleTheme }) {
  const [health, setHealth] = useState(null);
  const [checking, setChecking] = useState(false);

  async function checkHealth() {
    setChecking(true);
    try {
      setHealth(await getDatabaseHealth());
    } catch {
      setHealth({ status: "unhealthy", postgresql: "disconnected", neo4j: "disconnected" });
    } finally {
      setChecking(false);
    }
  }

  useEffect(() => {
    checkHealth();
  }, []);

  return (
    <div className="page-stack fade-in-up">
      <div className="page-header">
        <div>
          <span className="kicker">PLATFORM CONFIGURATION</span>
          <h1>Settings & Diagnostics</h1>
          <p>Manage workspace appearance, verify dual-database connectivity, and inspect Risk Engine thresholds.</p>
        </div>
      </div>

      <div className="grid-2-col">
        <div className="panel form-stack">
          <span className="kicker">APPEARANCE</span>
          <h3>Interface Theme</h3>
          <p className="muted-text">Switch between the Obsidian Command dark theme and Editorial Slate light theme.</p>
          <div className="theme-options">
            <button
              type="button"
              className={`theme-card ${theme === "dark" ? "active" : ""}`}
              onClick={() => onToggleTheme("dark")}
            >
              <Moon size={18} />
              <div>
                <strong>Obsidian Command</strong>
                <small>High-contrast dark intelligence workspace</small>
              </div>
            </button>
            <button
              type="button"
              className={`theme-card ${theme === "light" ? "active" : ""}`}
              onClick={() => onToggleTheme("light")}
            >
              <Sun size={18} />
              <div>
                <strong>Editorial Slate</strong>
                <small>Clean daylight investigation view</small>
              </div>
            </button>
          </div>
        </div>

        <div className="panel form-stack">
          <div className="panel-head">
            <div>
              <span className="kicker">INFRASTRUCTURE</span>
              <h3>Dual-Database Health</h3>
            </div>
            <button type="button" className="btn-ghost" onClick={checkHealth} disabled={checking}>
              <RefreshCw size={14} className={checking ? "spin" : ""} /> Probe
            </button>
          </div>
          <div className="health-rows">
            <div className="health-row">
              <span><Database size={16} /> PostgreSQL (Application Store)</span>
              <RiskBadge level={health?.postgresql === "connected" ? "CONNECTED" : "HIGH"} size="sm" />
            </div>
            <div className="health-row">
              <span><Database size={16} /> Neo4j (Graph & Ring Store)</span>
              <RiskBadge
                level={
                  health?.neo4j === "connected"
                    ? "CONNECTED"
                    : health?.neo4j === "unconfigured"
                    ? "PENDING"
                    : "HIGH"
                }
                size="sm"
              />
            </div>
          </div>
        </div>
      </div>

      <div className="grid-2-col">
        <div className="panel form-stack">
          <span className="kicker">RISK ENGINE BANDS</span>
          <h3>Probability Categorization</h3>
          <div className="band-list">
            <div className="band-row"><RiskBadge level="LOW" /><span>0% – 39% probability · Routine monitoring</span></div>
            <div className="band-row"><RiskBadge level="MEDIUM" /><span>40% – 69% probability · Secondary review</span></div>
            <div className="band-row"><RiskBadge level="HIGH" /><span>70% – 100% probability · Auto-alert & escalation</span></div>
          </div>
        </div>

        <div className="panel form-stack">
          <span className="kicker">ML & GNN STACK</span>
          <h3>Active Models</h3>
          <div className="band-list">
            <div className="band-row"><Cpu size={16} /><span><strong>GraphSAGE v1</strong> — Transaction & Account Risk Scoring</span></div>
            <div className="band-row"><ShieldCheck size={16} /><span><strong>GAT (Graph Attention)</strong> — Neighbor Attention Explainability</span></div>
            <div className="band-row"><Cpu size={16} /><span><strong>Random Forest</strong> — Non-graph PaySim Baseline Benchmark</span></div>
          </div>
        </div>
      </div>
    </div>
  );
}
