import { useEffect, useState } from "react";
import { GitBranch, Network, Search, ShieldAlert } from "lucide-react";
import {
  getAccountGraph,
  getFraudRingCandidates,
  getGatTransactionExplanation,
  getMoneyFlows,
} from "../api.js";
import { ExplanationPanel } from "../components/ExplanationPanel.jsx";
import { FraudGraph } from "../components/FraudGraph.jsx";
import { formatCurrency, RiskBadge } from "../components/RiskBadge.jsx";

export function NetworkPage({ initialAccountRef = "", notify }) {
  const [tab, setTab] = useState("explorer");
  const [accountRef, setAccountRef] = useState(initialAccountRef || "C1231006815");
  const [graph, setGraph] = useState(null);
  const [loadingGraph, setLoadingGraph] = useState(false);
  const [graphError, setGraphError] = useState("");
  const [selectedNode, setSelectedNode] = useState(null);

  // Money flows
  const [flows, setFlows] = useState(null);
  const [flowLoading, setFlowLoading] = useState(false);
  const [highlightedNodes, setHighlightedNodes] = useState([]);

  // GAT explanation
  const [gatExp, setGatExp] = useState(null);
  const [gatLoading, setGatLoading] = useState(false);
  const [gatError, setGatError] = useState("");

  // Fraud rings
  const [rings, setRings] = useState([]);
  const [ringsLoading, setRingsLoading] = useState(false);
  const [ringsError, setRingsError] = useState("");

  useEffect(() => {
    if (initialAccountRef) {
      setAccountRef(initialAccountRef);
      loadAccountNetwork(initialAccountRef);
    }
  }, [initialAccountRef]);

  async function loadAccountNetwork(target = accountRef) {
    if (!target.trim()) return;
    setLoadingGraph(true);
    setGraphError("");
    setSelectedNode(null);
    setHighlightedNodes([]);
    try {
      const data = await getAccountGraph(target.trim(), 50);
      setGraph(data);
      setFlows(null);
    } catch (err) {
      setGraphError(err.message);
      setGraph(null);
    } finally {
      setLoadingGraph(false);
    }
  }

  async function handleTraceMoneyFlow() {
    if (!accountRef.trim()) return;
    setFlowLoading(true);
    try {
      const data = await getMoneyFlows(accountRef.trim(), { maxHops: 3, limit: 15 });
      setFlows(data);
      const pathNodes = new Set();
      (data.paths || []).forEach((p) => {
        (p.accounts || []).forEach((a) => pathNodes.add(`Account:${a}`));
      });
      setHighlightedNodes([...pathNodes]);
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setFlowLoading(false);
    }
  }

  async function handleSelectNode(nodeData) {
    setSelectedNode(nodeData);
    setGatExp(null);
    setGatError("");
    if (nodeData.label === "Transaction") {
      const txRef = nodeData.id.replace(/^Transaction:/, "");
      setGatLoading(true);
      setGatError("");
      try {
        setGatExp(await getGatTransactionExplanation(txRef));
      } catch (err) {
        setGatError(err.message);
        setGatExp(null);
      } finally {
        setGatLoading(false);
      }
    }
  }

  async function loadRings() {
    setRingsLoading(true);
    setRingsError("");
    try {
      const res = await getFraudRingCandidates({ limit: 30, minAccounts: 2 });
      setRings(res.candidates || []);
    } catch (err) {
      setRingsError(err.message);
    } finally {
      setRingsLoading(false);
    }
  }

  useEffect(() => {
    if (tab === "rings" && rings.length === 0 && !ringsError) {
      loadRings();
    }
  }, [tab]);

  return (
    <div className="page-stack fade-in-up">
      <div className="page-header">
        <div>
          <span className="kicker">NEO4J GRAPH INTELLIGENCE</span>
          <h1>Network Explorer & Fraud Rings</h1>
          <p>
            Interactive heterogeneous graph (Account, Transaction, Device, IP, Merchant, Session), money-flow tracing, and ring scoring.
          </p>
        </div>
        <div className="tab-switch">
          <button
            type="button"
            className={`tab-btn ${tab === "explorer" ? "active" : ""}`}
            onClick={() => setTab("explorer")}
          >
            <Network size={15} /> Graph & Money Flow
          </button>
          <button
            type="button"
            className={`tab-btn ${tab === "rings" ? "active" : ""}`}
            onClick={() => setTab("rings")}
          >
            <ShieldAlert size={15} /> Fraud Ring Candidates
          </button>
        </div>
      </div>

      {tab === "explorer" ? (
        <>
          <div className="filter-bar">
            <div className="search-box">
              <Search size={15} />
              <input
                type="text"
                value={accountRef}
                onChange={(e) => setAccountRef(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && loadAccountNetwork()}
                placeholder="Enter Account ID (e.g., C1231006815)..."
              />
            </div>
            <button
              type="button"
              className="btn-primary"
              onClick={() => loadAccountNetwork()}
              disabled={loadingGraph}
            >
              {loadingGraph ? "Querying Neo4j..." : "Load Neighborhood"}
            </button>
            <button
              type="button"
              className="btn-ghost"
              onClick={handleTraceMoneyFlow}
              disabled={flowLoading || !graph}
            >
              <GitBranch size={15} />
              {flowLoading ? "Tracing..." : "Trace Money Flows"}
            </button>
          </div>

          {graphError && (
            <div className="inline-alert warn network-error" role="status">
              <strong>{graphError}</strong>
              <span>Check the account ID, or choose an account from the Accounts page and open its network.</span>
            </div>
          )}

          <div className="network-split">
            <div className="panel graph-panel">
              {graph ? (
                <FraudGraph
                  graph={graph}
                  selectedNodeId={selectedNode?.id}
                  highlightedNodeIds={highlightedNodes}
                  onSelectNode={handleSelectNode}
                />
              ) : (
                <div className="empty-stage">
                  <Network size={32} />
                  <h3>Enter an Account ID to render its Neo4j subgraph</h3>
                  <p>Inspect shared devices, IPs, merchants, sessions, and multi-hop transfer chains.</p>
                </div>
              )}
            </div>

            <div className="side-inspector">
              <div className="panel">
                <span className="kicker">NODE INSPECTOR</span>
                {selectedNode ? (
                  <div className="inspector-body">
                    <div className="inspector-title">
                      <RiskBadge level={selectedNode.label} size="sm" />
                      <code className="mono">{selectedNode.display}</code>
                    </div>
                    <pre className="json-mini">
                      {JSON.stringify(
                        Object.fromEntries(
                          Object.entries(selectedNode).filter(
                            ([k]) => !["id", "display", "label"].includes(k)
                          )
                        ),
                        null,
                        2
                      )}
                    </pre>
                  </div>
                ) : (
                  <p className="muted-text">Click any node in the graph to inspect its attributes and GAT attention.</p>
                )}
              </div>

              {selectedNode?.label === "Transaction" && (
                <div className="panel">
                  <ExplanationPanel explanation={gatExp} loading={gatLoading} error={gatError} />
                </div>
              )}

              {flows && (
                <div className="panel">
                  <span className="kicker">TRACED MONEY FLOWS</span>
                  <h4>{(flows.paths || []).length} Laundering-Style Chains</h4>
                  <div className="flow-list">
                    {(flows.paths || []).slice(0, 6).map((p, idx) => (
                      <div className="flow-item" key={idx}>
                        <div className="mono flow-accounts">
                          {(p.accounts || []).join(" → ")}
                        </div>
                        <small>
                          Total: {formatCurrency(p.total_amount)} · {p.hop_count} hops
                        </small>
                      </div>
                    ))}
                    {(flows.paths || []).length === 0 && (
                      <p className="muted-text">No multi-hop outgoing transfer chains found.</p>
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>
        </>
      ) : (
        <div className="panel table-panel">
          <div className="panel-head">
            <div>
              <span className="kicker">CLUSTER ANALYSIS</span>
              <h3>Detected Fraud Ring Candidates</h3>
            </div>
            <button type="button" className="btn-ghost" onClick={loadRings} disabled={ringsLoading}>
              Refresh Rings
            </button>
          </div>
          {ringsError && <div className="inline-alert warn">{ringsError}</div>}
          <table className="fg-table">
            <thead>
              <tr>
                <th>Shared Entity</th>
                <th>Type</th>
                <th>Connected Accounts</th>
                <th>Internal Transfers</th>
                <th>Signal Score</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {ringsLoading ? (
                <tr><td colSpan="6" className="table-empty">Scanning Neo4j clusters...</td></tr>
              ) : rings.length === 0 ? (
                <tr><td colSpan="6" className="table-empty">No shared Device or IP groups meet the current filters.</td></tr>
              ) : (
                rings.map((ring, idx) => (
                  <tr key={idx}>
                    <td className="mono"><strong>{ring.shared_entity_ref}</strong></td>
                    <td><span className="type-chip">{ring.shared_entity_type}</span></td>
                    <td className="mono">{ring.account_count ?? ring.account_refs?.length ?? 0}</td>
                    <td className="mono">{ring.internal_transfer_count ?? 0}</td>
                    <td>
                    <div className="ring-risk-cell"><RiskBadge
                        level={
                        (ring.signal_score ?? 0) >= 70
                            ? "HIGH"
                            : (ring.signal_score ?? 0) >= 40
                            ? "MEDIUM"
                            : "LOW"
                        }
                        size="sm"
                    /><span className="mono ring-score">{ring.signal_score ?? 0}<small>/100</small></span></div>
                    </td>
                    <td>
                      {ring.account_refs?.[0] && (
                        <button
                          type="button"
                          className="btn-mini"
                          onClick={() => {
                            setAccountRef(ring.account_refs[0]);
                            setTab("explorer");
                            loadAccountNetwork(ring.account_refs[0]);
                          }}
                        >
                          Inspect Ring
                        </button>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
