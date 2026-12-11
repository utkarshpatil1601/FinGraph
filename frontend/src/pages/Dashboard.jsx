import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  Cpu,
  FolderKanban,
  Network,
  RefreshCw,
  ShieldAlert,
  TrendingUp,
} from "lucide-react";
import { getDashboardAnalytics } from "../api.js";
import { formatNumber } from "../components/RiskBadge.jsx";
import {
  FeatureImportanceChart,
  ModelComparisonChart,
  RiskDonutChart,
  Sparkline,
  TransactionTypeBarChart,
} from "../components/Visualizations.jsx";

export function DashboardPage({ summary, summaryState, onRefresh, navigate }) {
  const [analytics, setAnalytics] = useState(null);
  const [analyticsLoading, setAnalyticsLoading] = useState(true);

  useEffect(() => {
    let active = true;
    setAnalyticsLoading(true);
    getDashboardAnalytics()
      .then((data) => {
        if (active) setAnalytics(data);
      })
      .catch(() => {})
      .finally(() => {
        if (active) setAnalyticsLoading(false);
      });
    return () => {
      active = false;
    };
  }, [summary]);

  const txCount = summary?.transaction_count ?? 0;
  const fraudCount = summary?.fraud_labeled_transaction_count ?? 0;
  const openAlerts = summary?.open_alert_count ?? 0;
  const highAlerts = summary?.high_risk_alert_count ?? 0;
  const openCases = summary?.open_case_count ?? 0;

  return (
    <div className="page-stack fade-in-up">
      <div className="page-header">
        <div>
          <span className="kicker">COMMAND CENTER · LIVE TELEMETRY</span>
          <h1>Fraud Intelligence Overview</h1>
          <p>
            Real-time graph risk posture, GNN vs baseline model benchmarks, and active investigation workload.
          </p>
        </div>
        <div className="header-actions">
          <button
            type="button"
            className="btn-ghost"
            onClick={onRefresh}
            disabled={summaryState === "loading"}
          >
            <RefreshCw size={15} className={summaryState === "loading" ? "spin" : ""} />
            Sync Telemetry
          </button>
          <button type="button" className="btn-primary" onClick={() => navigate("/network")}>
            <Network size={15} />
            Open Network Explorer
          </button>
        </div>
      </div>

      {/* KPI Grid */}
      <section className="kpi-grid">
        <div className="kpi-card tone-emerald" onClick={() => navigate("/transactions")}>
          <div className="kpi-top">
            <span>Total Transactions</span>
            <Activity size={17} />
          </div>
          <div className="kpi-main">
            <strong>{summaryState === "ready" ? formatNumber(txCount) : "—"}</strong>
            <Sparkline points={[18, 22, 19, 31, 29, 44, 41, 52]} color="var(--emerald)" />
          </div>
          <div className="kpi-foot">
            <span>PaySim ledger records</span>
            <ArrowUpRight size={14} />
          </div>
        </div>

        <div className="kpi-card tone-danger" onClick={() => navigate("/transactions")}>
          <div className="kpi-top">
            <span>Fraud Labelled</span>
            <AlertTriangle size={17} />
          </div>
          <div className="kpi-main">
            <strong>{summaryState === "ready" ? formatNumber(fraudCount) : "—"}</strong>
            <Sparkline points={[5, 8, 6, 12, 11, 15, 13, 18]} color="var(--danger)" />
          </div>
          <div className="kpi-foot">
            <span>{txCount ? `${((fraudCount / txCount) * 100).toFixed(2)}% of total` : "Awaiting data"}</span>
            <ArrowUpRight size={14} />
          </div>
        </div>

        <div className="kpi-card tone-warn" onClick={() => navigate("/alerts")}>
          <div className="kpi-top">
            <span>Active Alerts</span>
            <ShieldAlert size={17} />
          </div>
          <div className="kpi-main">
            <strong>{summaryState === "ready" ? formatNumber(openAlerts) : "—"}</strong>
            <Sparkline points={[14, 17, 15, 19, 24, 21, 26, 22]} color="var(--warn)" />
          </div>
          <div className="kpi-foot">
            <span>{highAlerts} HIGH severity pending</span>
            <ArrowUpRight size={14} />
          </div>
        </div>

        <div className="kpi-card tone-cyan" onClick={() => navigate("/cases")}>
          <div className="kpi-top">
            <span>Open Cases</span>
            <FolderKanban size={17} />
          </div>
          <div className="kpi-main">
            <strong>{summaryState === "ready" ? formatNumber(openCases) : "—"}</strong>
            <Sparkline points={[4, 6, 8, 7, 11, 10, 14, 16]} color="var(--cyan)" />
          </div>
          <div className="kpi-foot">
            <span>Closed-loop investigations</span>
            <ArrowUpRight size={14} />
          </div>
        </div>
      </section>

      {/* Visualizations Row 1 */}
      <section className="grid-2-col">
        <div className="panel">
          <div className="panel-head">
            <div>
              <span className="kicker">TRANSACTION LEDGER</span>
              <h3>Volume & Mix by Transaction Type</h3>
            </div>
            <TrendingUp size={18} className="icon-muted" />
          </div>
          {analyticsLoading ? (
            <div className="shimmer-block" />
          ) : (
            <TransactionTypeBarChart items={analytics?.type_breakdown || []} />
          )}
        </div>

        <div className="panel">
          <div className="panel-head">
            <div>
              <span className="kicker">RISK ENGINE BANDS</span>
              <h3>GNN Assessment Distribution</h3>
            </div>
            <ShieldAlert size={18} className="icon-muted" />
          </div>
          {analyticsLoading ? (
            <div className="shimmer-block" />
          ) : (
            <RiskDonutChart counts={analytics?.risk_level_breakdown} />
          )}
        </div>
      </section>

      {/* Visualizations Row 2: ML Benchmarks */}
      <section className="grid-2-col">
        <div className="panel">
          <div className="panel-head">
            <div>
              <span className="kicker">QUANTITATIVE BENCHMARK</span>
              <h3>Baseline ML vs GraphSAGE vs GAT</h3>
            </div>
            <Cpu size={18} className="icon-muted" />
          </div>
          {analyticsLoading ? (
            <div className="shimmer-block" />
          ) : (
            <ModelComparisonChart comparison={analytics?.model_comparison || {}} />
          )}
        </div>

        <div className="panel">
          <div className="panel-head">
            <div>
              <span className="kicker">FEATURE IMPORTANCE</span>
              <h3>Top Fraud Signal Drivers</h3>
            </div>
            <Activity size={18} className="icon-muted" />
          </div>
          {analyticsLoading ? (
            <div className="shimmer-block" />
          ) : (
            <FeatureImportanceChart features={analytics?.top_features || []} />
          )}
        </div>
      </section>
    </div>
  );
}
