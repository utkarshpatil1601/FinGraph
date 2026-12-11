import { useEffect, useState } from "react";
import {
  Activity,
  ArrowLeftRight,
  Command,
  FileText,
  FolderKanban,
  LayoutDashboard,
  LogOut,
  Moon,
  Network,
  RefreshCw,
  Search,
  Settings,
  ShieldAlert,
  Sun,
  Users,
  X,
} from "lucide-react";
import { getDashboardSummary } from "./api.js";
import { AccountsPage } from "./pages/Accounts.jsx";
import { AccountDetailPage } from "./pages/AccountDetail.jsx";
import { AlertsPage } from "./pages/Alerts.jsx";
import { CaseDetailPage } from "./pages/CaseDetail.jsx";
import { CasesPage } from "./pages/Cases.jsx";
import { DashboardPage } from "./pages/Dashboard.jsx";
import { LoginPage } from "./pages/Login.jsx";
import { NetworkPage } from "./pages/Network.jsx";
import { ReportsPage } from "./pages/Reports.jsx";
import { SettingsPage } from "./pages/Settings.jsx";
import { TransactionDetailPage } from "./pages/TransactionDetail.jsx";
import { TransactionsPage } from "./pages/Transactions.jsx";

const NAV_ITEMS = [
  { path: "/dashboard", label: "Overview", icon: LayoutDashboard, group: "INTELLIGENCE" },
  { path: "/transactions", label: "Transactions", icon: ArrowLeftRight, group: "INTELLIGENCE" },
  { path: "/accounts", label: "Accounts", icon: Users, group: "INTELLIGENCE" },
  { path: "/network", label: "Network & Rings", icon: Network, group: "GRAPH OPS" },
  { path: "/alerts", label: "Alerts", icon: ShieldAlert, group: "INVESTIGATION" },
  { path: "/cases", label: "Cases", icon: FolderKanban, group: "INVESTIGATION" },
  { path: "/reports", label: "Reports", icon: FileText, group: "INVESTIGATION" },
  { path: "/settings", label: "Settings", icon: Settings, group: "SYSTEM" },
];

function getInitialPath() {
  const path = window.location.pathname;
  return path === "/" ? "/dashboard" : path;
}

export function App() {
  const [route, setRoute] = useState(getInitialPath);
  const [user, setUser] = useState(() => {
    try {
      const saved = localStorage.getItem("fingraph_user");
      return saved ? JSON.parse(saved) : { username: "analyst", display_name: "Risk Investigator", role: "Senior Fraud Investigator" };
    } catch {
      return { username: "analyst", display_name: "Risk Investigator", role: "Senior Fraud Investigator" };
    }
  });
  const [theme, setTheme] = useState(() => localStorage.getItem("fingraph_theme") || "dark");
  const [networkAccountRef, setNetworkAccountRef] = useState("");
  const [summary, setSummary] = useState(null);
  const [summaryState, setSummaryState] = useState("loading");
  const [toasts, setToasts] = useState([]);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [paletteQuery, setPaletteQuery] = useState("");

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("fingraph_theme", theme);
  }, [theme]);

  useEffect(() => {
    const onPop = () => setRoute(getInitialPath());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  useEffect(() => {
    const onKey = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      }
      if (e.key === "Escape") setPaletteOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  function navigate(nextPath) {
    if (nextPath !== route) {
      window.history.pushState({}, "", nextPath);
      setRoute(nextPath);
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
    setPaletteOpen(false);
  }

  function notify(message, type = "info") {
    const id = Date.now() + Math.random();
    setToasts((prev) => [...prev, { id, message, type }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4200);
  }

  async function refreshSummary() {
    setSummaryState("loading");
    try {
      setSummary(await getDashboardSummary());
      setSummaryState("ready");
    } catch {
      setSummaryState("error");
    }
  }

  useEffect(() => {
    refreshSummary();
  }, []);

  function openAccountInNetwork(accountRef) {
    setNetworkAccountRef(accountRef);
    navigate("/network");
  }

  if (route === "/login") {
    return (
      <LoginPage
        onLoginSuccess={(u) => {
          setUser(u);
          localStorage.setItem("fingraph_user", JSON.stringify(u));
          navigate("/dashboard");
          notify(`Welcome back, ${u.display_name}`, "success");
        }}
      />
    );
  }

  const txMatch = route.match(/^\/transactions\/(\d+)$/);
  const accMatch = route.match(/^\/accounts\/([^/]+)$/);
  const caseMatch = route.match(/^\/cases\/(\d+)$/);
  const reportMatch = route.match(/^\/reports\/(\d+)$/);

  const activeBase =
    txMatch ? "/transactions" :
    accMatch ? "/accounts" :
    caseMatch ? "/cases" :
    reportMatch ? "/reports" :
    route;

  const currentNav = NAV_ITEMS.find((n) => n.path === activeBase) || NAV_ITEMS[0];

  const paletteMatches = NAV_ITEMS.filter((item) =>
    item.label.toLowerCase().includes(paletteQuery.toLowerCase())
  );

  return (
    <div className="app-shell">
      <aside className="sidebar no-print">
        <button
          type="button"
          className="brand"
          onClick={() => navigate("/dashboard")}
        >
          <span className="brand-mark">
            <Activity size={19} strokeWidth={2.5} />
          </span>
          <span className="brand-copy">
            <strong>FinGraph</strong>
            <small>FRAUD INTELLIGENCE</small>
          </span>
        </button>

        <button
          type="button"
          className="cmd-trigger"
          onClick={() => setPaletteOpen(true)}
        >
          <Search size={14} />
          <span>Quick jump...</span>
          <kbd><Command size={11} />K</kbd>
        </button>

        <nav className="main-nav" aria-label="Main navigation">
          {["INTELLIGENCE", "GRAPH OPS", "INVESTIGATION", "SYSTEM"].map((grp) => (
            <div className="nav-group" key={grp}>
              <div className="nav-caption">{grp}</div>
              {NAV_ITEMS.filter((i) => i.group === grp).map(({ path, label, icon: Icon }) => (
                <button
                  key={path}
                  type="button"
                  className={`nav-item ${activeBase === path ? "active" : ""}`}
                  onClick={() => navigate(path)}
                >
                  <Icon size={16} strokeWidth={1.9} />
                  <span>{label}</span>
                  {path === "/alerts" && (summary?.open_alert_count ?? 0) > 0 && (
                    <span className="nav-pill warn">{summary.open_alert_count}</span>
                  )}
                  {path === "/cases" && (summary?.open_case_count ?? 0) > 0 && (
                    <span className="nav-pill">{summary.open_case_count}</span>
                  )}
                </button>
              ))}
            </div>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="model-card">
            <div className="model-card-heading">
              <span className="live-dot" /> GNN ENGINE
            </div>
            <strong>GraphSAGE + GAT</strong>
            <div className="model-meta"><span>Risk bands</span><b>LOW / MED / HIGH</b></div>
          </div>

          <div className="user-profile">
            <div className="avatar">
              {(user?.display_name || "AN").slice(0, 2).toUpperCase()}
            </div>
            <div className="user-copy">
              <strong>{user?.display_name || "Analyst"}</strong>
              <small>{user?.role || "Investigator"}</small>
            </div>
            <button
              type="button"
              className="icon-btn"
              title="Sign out"
              onClick={() => navigate("/login")}
            >
              <LogOut size={15} />
            </button>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar no-print">
          <div className="breadcrumb">
            <span>FinGraph</span>
            <span className="crumb-slash">/</span>
            <strong>{currentNav.label}</strong>
          </div>
          <div className="topbar-actions">
            <div className={`connection-state ${summaryState === "ready" ? "online" : summaryState === "loading" ? "checking" : "offline"}`}>
              <span className="status-dot" />
              <span>{summaryState === "ready" ? "API connected" : summaryState === "loading" ? "Syncing" : "API offline"}</span>
            </div>
            <button
              type="button"
              className="icon-btn"
              title="Toggle theme"
              onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            >
              {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
            </button>
            <button
              type="button"
              className="icon-btn"
              title="Refresh summary"
              onClick={refreshSummary}
            >
              <RefreshCw size={15} className={summaryState === "loading" ? "spin" : ""} />
            </button>
          </div>
        </header>

        <div className="content-wrap">
          {txMatch ? (
            <TransactionDetailPage
              transactionId={txMatch[1]}
              navigate={navigate}
              notify={notify}
              onOpenNetwork={openAccountInNetwork}
            />
          ) : accMatch ? (
            <AccountDetailPage
              accountRef={decodeURIComponent(accMatch[1])}
              navigate={navigate}
              notify={notify}
              onOpenNetwork={openAccountInNetwork}
            />
          ) : caseMatch ? (
            <CaseDetailPage
              caseId={caseMatch[1]}
              navigate={navigate}
              notify={notify}
              onSummaryChange={refreshSummary}
              onOpenNetwork={openAccountInNetwork}
            />
          ) : reportMatch ? (
            <ReportsPage
              selectedCaseId={Number(reportMatch[1])}
              navigate={navigate}
              notify={notify}
            />
          ) : route === "/transactions" ? (
            <TransactionsPage navigate={navigate} notify={notify} />
          ) : route === "/accounts" ? (
            <AccountsPage navigate={navigate} notify={notify} />
          ) : route === "/network" ? (
            <NetworkPage initialAccountRef={networkAccountRef} notify={notify} />
          ) : route === "/alerts" ? (
            <AlertsPage navigate={navigate} notify={notify} onSummaryChange={refreshSummary} />
          ) : route === "/cases" ? (
            <CasesPage navigate={navigate} notify={notify} onSummaryChange={refreshSummary} />
          ) : route === "/reports" ? (
            <ReportsPage navigate={navigate} notify={notify} />
          ) : route === "/settings" ? (
            <SettingsPage theme={theme} onToggleTheme={setTheme} />
          ) : (
            <DashboardPage
              summary={summary}
              summaryState={summaryState}
              onRefresh={refreshSummary}
              navigate={navigate}
            />
          )}
        </div>
      </main>

      {/* Command Palette */}
      {paletteOpen && (
        <div className="modal-backdrop" onClick={() => setPaletteOpen(false)}>
          <div className="palette-card" onClick={(e) => e.stopPropagation()}>
            <div className="palette-input-row">
              <Search size={16} />
              <input
                autoFocus
                value={paletteQuery}
                onChange={(e) => setPaletteQuery(e.target.value)}
                placeholder="Jump to page or enter Account ID..."
              />
              <button type="button" className="icon-btn" onClick={() => setPaletteOpen(false)}>
                <X size={15} />
              </button>
            </div>
            <div className="palette-list">
              {paletteMatches.map(({ path, label, icon: Icon }) => (
                <button
                  key={path}
                  type="button"
                  className="palette-item"
                  onClick={() => navigate(path)}
                >
                  <Icon size={15} />
                  <span>{label}</span>
                  <small className="mono">{path}</small>
                </button>
              ))}
              {paletteQuery.trim().length >= 3 && (
                <button
                  type="button"
                  className="palette-item accent"
                  onClick={() => openAccountInNetwork(paletteQuery.trim())}
                >
                  <Network size={15} />
                  <span>Inspect "{paletteQuery.trim()}" in Network Explorer</span>
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Toast Stack */}
      <div className="toast-stack no-print">
        {toasts.map((t) => (
          <div key={t.id} className={`toast-item ${t.type}`}>
            <span>{t.message}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export default App;
