import { useEffect, useRef, useState } from "react";
import { Maximize2, ZoomIn, ZoomOut, RotateCcw } from "lucide-react";

const NODE_COLORS = {
  Account: "#10b981",
  Transaction: "#f43f5e",
  Device: "#38bdf8",
  IP: "#f59e0b",
  Merchant: "#a855f7",
  Session: "#ec4899",
};

const RELATION_COLORS = {
  SENT: "#0f8f75", RECEIVED: "#32a88a", SENT_BY: "#526b82", RECEIVED_BY: "#526b82",
  USES_DEVICE: "#1684a8", USES_IP: "#c17a15", USES_MERCHANT: "#8652b8",
  LOGIN_FROM: "#bd4f87", CONNECTED_TO: "#617789",
};

export function FraudGraph({
  graph,
  selectedNodeId,
  highlightedNodeIds = [],
  onSelectNode,
  height = "500px",
}) {
  const containerRef = useRef(null);
  const cyRef = useRef(null);
  const [layoutName, setLayoutName] = useState("cose");

  useEffect(() => {
    if (!containerRef.current || !graph) return undefined;
    let cancelled = false;
    let instance;

    import("cytoscape").then(({ default: cytoscape }) => {
      if (cancelled || !containerRef.current) return;

      const elements = [
        ...(graph.nodes || []).map((node) => ({
          data: {
            id: node.id,
            label: node.label,
            display:
              node.label === "Transaction"
                ? `${node.properties?.type || "TX"} · $${Math.round(
                    node.properties?.amount || 0
                  ).toLocaleString()}`
                : node.properties?.id || node.id,
            ...node.properties,
          },
        })),
        ...(graph.edges || []).map((edge, idx) => ({
          data: {
            id: `e-${idx}-${edge.source}-${edge.target}`,
            source: edge.source,
            target: edge.target,
            label: edge.type,
          },
        })),
      ];

      instance = cytoscape({
        container: containerRef.current,
        elements,
        layout: {
          name: layoutName,
          animate: true,
          animationDuration: 550,
          padding: 36,
          nodeRepulsion: 12500,
          idealEdgeLength: 105,
          edgeElasticity: 90,
          gravity: 0.24,
          numIter: 900,
          concentric: (node) => ({ Account: 6, Transaction: 5, Device: 3, IP: 3, Merchant: 2, Session: 1 }[node.data("label")] || 0),
          levelWidth: () => 1,
        },
        style: [
          {
            selector: "node",
            style: {
              label: "data(display)",
              "font-family": "IBM Plex Mono, monospace",
              "font-size": "10px",
              color: "#243a45",
              "text-valign": "bottom",
              "text-margin-y": 6,
              "text-background-color": "#ffffff",
              "text-background-opacity": 0.92,
              "text-background-padding": "3px",
              "text-background-shape": "roundrectangle",
              width: 24,
              height: 24,
              "border-width": 2,
              "border-color": "#ffffff",
              "border-opacity": 0.92,
              "overlay-opacity": 0,
              "background-color": (ele) =>
                NODE_COLORS[ele.data("label")] || "#64748b",
            },
          },
          {
            selector: 'node[label="Account"]',
            style: { width: 36, height: 36, shape: "ellipse", "border-width": 3 },
          },
          {
            selector: 'node[label="Transaction"]',
            style: { shape: "diamond", width: 26, height: 26 },
          },
          {
            selector: 'node[label="Device"]',
            style: { shape: "round-rectangle", width: 24, height: 24 },
          },
          {
            selector: 'node[label="IP"]',
            style: { shape: "hexagon", width: 24, height: 24 },
          },
          {
            selector: 'node[label="Merchant"]',
            style: { shape: "barrel", width: 26, height: 26 },
          },
          {
            selector: "edge",
            style: {
              width: 2,
              "line-color": (edge) => RELATION_COLORS[edge.data("label")] || "#91a4ac",
              "target-arrow-color": (edge) => RELATION_COLORS[edge.data("label")] || "#91a4ac",
              "target-arrow-shape": "triangle",
              "curve-style": "bezier",
              label: "",
              "font-family": "IBM Plex Mono, monospace",
              "font-size": "8px",
              color: "#334b58",
              "text-rotation": "autorotate",
              "text-background-color": "#ffffff",
              "text-background-opacity": 0.95,
              "text-background-padding": "2px",
            },
          },
          { selector: "edge:selected, edge:active", style: { label: "data(label)", width: 3, "z-index": 10 } },
          { selector: "edge:hover", style: { label: "data(label)", width: 3, "z-index": 10 } },
          {
            selector: "node.highlighted",
            style: {
              "border-color": "#38bdf8",
              "border-width": 4,
              width: 34,
              height: 34,
            },
          },
          {
            selector: "node:selected",
            style: {
              "border-color": "#ffffff",
              "border-width": 3,
            },
          },
        ],
      });

      cyRef.current = instance;
      instance.on("tap", "node", (event) => {
        const data = event.target.data();
        if (onSelectNode) onSelectNode(data);
      });
    });

    return () => {
      cancelled = true;
      cyRef.current = null;
      if (instance) instance.destroy();
    };
  }, [graph, layoutName]);

  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.nodes().removeClass("highlighted");
    cy.nodes().unselect();
    highlightedNodeIds.forEach((id) => {
      cy.getElementById(id).addClass("highlighted");
    });
    if (selectedNodeId) {
      cy.getElementById(selectedNodeId).select();
    }
  }, [highlightedNodeIds, selectedNodeId]);

  const zoomBy = (factor) => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.zoom({ level: cy.zoom() * factor, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } });
  };

  const fitGraph = () => {
    const cy = cyRef.current;
    if (cy) cy.fit(undefined, 32);
  };

  const rerunLayout = () => {
    const cy = cyRef.current;
    if (cy) cy.layout({
      name: layoutName, animate: true, animationDuration: 500, padding: 52,
      nodeRepulsion: 12500, idealEdgeLength: 105,
      concentric: (node) => ({ Account: 6, Transaction: 5, Device: 3, IP: 3, Merchant: 2, Session: 1 }[node.data("label")] || 0),
      levelWidth: () => 1,
    }).run();
  };

  return (
    <div className="graph-stage-wrap">
      <div className="graph-toolbar">
        <div className="graph-toolbar-meta">
          <div className="graph-counts"><strong>{(graph.nodes || []).length}</strong> nodes <span>·</span> <strong>{(graph.edges || []).length}</strong> links</div>
          <div className="graph-legend">
          {Object.entries(NODE_COLORS).map(([type, color]) => (
            <span className="graph-legend-item" key={type}>
              <i style={{ background: color }} />
              {type}
            </span>
          ))}
          </div>
        </div>
        <div className="graph-controls">
          <select
            className="fg-select compact"
            value={layoutName}
            onChange={(e) => setLayoutName(e.target.value)}
            aria-label="Graph layout"
          >
            <option value="cose">Force-Directed (CoSE)</option>
            <option value="concentric">Concentric Rings</option>
            <option value="breadthfirst">Hierarchy (Money Flow)</option>
            <option value="circle">Circle</option>
          </select>
          <button type="button" className="icon-btn" onClick={() => zoomBy(1.25)} title="Zoom in">
            <ZoomIn size={15} />
          </button>
          <button type="button" className="icon-btn" onClick={() => zoomBy(0.8)} title="Zoom out">
            <ZoomOut size={15} />
          </button>
          <button type="button" className="icon-btn" onClick={fitGraph} title="Fit to screen">
            <Maximize2 size={15} />
          </button>
          <button type="button" className="icon-btn" onClick={rerunLayout} title="Re-run layout">
            <RotateCcw size={15} />
          </button>
        </div>
      </div>
      <div
        ref={containerRef}
        className="graph-canvas"
        style={{ height }}
        aria-label="Interactive fraud network graph"
      />
    </div>
  );
}
