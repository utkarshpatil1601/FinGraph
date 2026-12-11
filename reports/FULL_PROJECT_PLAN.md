# FinGraph — Full Project Plan and Status

## 1. Project overview

**FinGraph: Intelligent Financial Fraud Detection and Investigation Platform**

FinGraph is a fraud-intelligence application built around PaySim transaction
data. It combines transaction scoring, a heterogeneous graph, relationship and
money-flow investigation, alerts, account risk, case management, and reporting.

The full PaySim ledger is available in the application. The current trained
graph models cover a reproducible 100,000-transaction sample. This is a complete
final-project implementation at that declared scope; it is not a production
fraud decision system and it does not claim GNN coverage of every ledger row.

## 2. Project goals

1. Preserve and search the complete PaySim transaction ledger.
2. Engineer temporally appropriate transaction features and construct a
   heterogeneous account/transaction graph.
3. Compare a non-graph baseline with GraphSAGE and GAT experiments.
4. Present transaction risk and account-level aggregated risk to investigators.
5. Provide graph neighborhood, money-flow, and fraud-ring review tools.
6. Connect risk findings to alerts, cases, decisions, and reports.
7. Document model limits, generated data, and evaluation results honestly.

## 3. Scope and success criteria

### Delivered scope

- All 6,362,620 PaySim transactions exist in the processed data and PostgreSQL
  ledger.
- A deterministic, seed-42 graph sample contains 100,000 transactions.
- All 100,000 graph-sample transactions have saved GraphSAGE assessments:
  70,226 in-sample training scores, 15,321 validation scores, and 14,453
  held-out test scores.
- The React/FastAPI application supports the dashboard, transaction and account
  views, graph exploration, money flows, heuristic ring candidates, alerts,
  cases, reports, and settings.
- GAT attention explanations work for training, validation, and test
  transactions inside the graph sample. Training-period explanations are
  identified as in-sample.

### Acceptance checks

- PostgreSQL and Neo4j health checks report connected.
- API ledger, account, graph, risk, alert, case, ring, money-flow, and report
  paths return expected results.
- Supported graph transactions show their saved scores; rows outside the graph
  are labeled clearly and are not represented as GNN-scored.
- Model output, retrospective labels, synthetic relationships, and heuristic
  ring scores are clearly distinguished in the UI and report.
- Python suite and production frontend build pass.

## 4. Data plan

### Source and processing

- **Source:** PaySim mobile-money simulator dataset (6,362,620 rows).
- Preserve the raw source; perform cleaning and feature engineering in separate
  processed files.
- Engineer transaction amount/type, balance changes, merchant indicator,
  temporal features, and prior-activity counts.
- Keep same-step and future transaction activity out of historical count
  features.
- Retain all processed rows for PostgreSQL ledger ingestion.

### Generated relationship data

PaySim does not contain device, IP, merchant, or session/login relationships.
FinGraph generates those fields for graph investigation. Describe these links as
synthetic; do not present them as observed customer data. Any fraud-aligned
synthetic generation mode must be excluded from unbiased performance claims.

### Data coverage

| Data layer | Current scope | Status |
|---|---:|---|
| Raw/engineered PaySim | 6,362,620 transactions | Complete |
| PostgreSQL transaction ledger | 6,362,620 transactions | Complete |
| PyTorch Geometric model graph | 100,000 transactions (~1.57%) | Complete at sample scope |
| GraphSAGE saved assessments | 100,000 graph transactions | Complete at sample scope |
| Outside-model-graph ledger rows | 6,262,620 transactions | Searchable; no current GNN score |

## 5. Graph schema

### Node types

- Account
- Transaction
- Device
- IP address
- Merchant
- Session/login

### Relationships

- Account sends transaction / transaction sent by account
- Account receives transaction / transaction received by account
- Account connected to account
- Account uses device, IP, merchant, and session

PyTorch Geometric `HeteroData` is used for model development and inference.
Neo4j is used for application graph queries and analyst exploration.

## 6. Architecture

See the [system architecture diagram](FinGraph_System_Architecture.png).

```text
PaySim → preprocessing/features → full PostgreSQL ledger
                             └──→ 100K heterogeneous graph sample
                                      ├──→ GraphSAGE / GAT training
                                      └──→ Neo4j relationship graph

React dashboard ↔ FastAPI
                    ├── PostgreSQL: transactions, risk, alerts, cases
                    ├── GraphSAGE: risk score for supported graph rows
                    ├── GAT: experimental attention explanations
                    └── Neo4j: neighborhoods, money flows, ring candidates
```

## 7. Model plan and current results

### Random Forest baseline

- Transaction-feature-only comparison model using a temporally split sample.
- The saved test result is unusually strong and should not be treated as proof
  that fraud detection generalizes to real financial data.
- A balance-feature ablation found that removing three engineered balance
  changes reduced recall from 0.912 to 0.353 (PR-AUC 0.908). Removing seven
  balance-level/change/ratio features reduced recall to 0.044 (PR-AUC 0.333).
- This shows strong dependence on PaySim balance mechanics. It is a sensitivity
  result, not proof of direct label leakage.

### GraphSAGE

- Transaction-node scoring on the 100,000-row heterogeneous graph.
- Saved threshold comparison on the 14,453-row temporal test period:

| Operating point | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Threshold 0.50 | 0.055 | 0.897 | 0.104 | 0.975 | 0.527 |
| Threshold 0.54, selected on validation | 0.675 | 0.397 | 0.500 | 0.975 | 0.527 |

- The threshold changes the precision/recall trade-off; it does not improve the
  ranking metrics. Only 68 fraud labels occur in the test period and seven in
  validation, so estimates are uncertain.
- Training-row scores are in-sample. Use validation/test rows for out-of-sample
  performance claims.

### GAT and explainability

- GAT is an experimental model; its reported operating threshold was selected
  on validation, not test.
- GAT attention explanations are available for sample transactions from all
  three temporal periods. Attention is diagnostic, not causal evidence.
- A single-candidate attention weight of 1.0 is a consequence of normalization,
  not proof that an entity is unusually important.

### Account-level risk

Aggregate available connected transaction assessments and neighborhood exposure
to provide account risk. It is an aggregation of model outputs and should not be
presented as an independently calibrated account model.

## 8. Application modules

| Module | Main responsibility | Status |
|---|---|---|
| Overview/dashboard | Portfolio counts and risk summaries | Implemented |
| Transactions | Search/filter ledger, inspect scores, coverage-aware scoring | Implemented |
| Accounts | Ledger summary, account risk, transactions | Implemented |
| Network & Rings | Graph neighborhood, money flows, ring candidates | Implemented |
| GAT explanation | Participant/entity/history attention diagnostics | Implemented for graph sample |
| Alerts | Review model-triggered alerts | Implemented |
| Cases | Create, assign, update status, notes, evidence, decision | Implemented |
| Reports | Structured investigation output | Implemented |
| Login/auth | Demo login surface and stub endpoint | Demo only; not secure authentication |

Fraud-ring scores are heuristic leads calculated from shared entities and
internal transfer activity; they are not fraud probabilities. Money-flow paths
show recorded graph relationships, not a finding of laundering.

## 9. Delivery phases and current status

The original solo-build plan is 16 weeks (approximately 3–4 months). The
implemented work maps to these phases:

| Phase | Planned work | Status |
|---|---|---|
| 1 · Foundation (weeks 1–3) | Inspect PaySim, engineer features, synthetic relationships, baseline | Complete |
| 2 · Graph/GNN (weeks 4–6) | Heterogeneous graph, Neo4j load, GraphSAGE and baseline comparison | Complete for 100K sample |
| 3 · Thin end-to-end app (weeks 7–9) | FastAPI, React, PostgreSQL/Neo4j, core pages | Complete |
| 4 · Model depth (weeks 10–11) | GAT experiment, risk bands, attention explanations | Complete for graph sample |
| 5 · Network investigation (week 12) | Ring-candidate and money-flow queries | Complete |
| 6 · Analyst workflow (weeks 13–14) | Transaction/account detail, alerts, cases, reports | Complete for project scope |
| 7 · Integration/review (weeks 15–16) | Tests, data import, documentation, walkthrough | Complete |

## 10. Verification plan

Run before a final review:

1. Start PostgreSQL and Neo4j; verify both through `/api/v1/health/database`.
2. Start FastAPI and the frontend using `reports/FINAL_REVIEW_RUNBOOK.md`.
3. Check full-ledger search, GNN-supported transaction, account risk, network
   neighborhood, GAT explanation, ring candidates, alerts, cases, and reports.
4. Verify the page labels rows outside the graph as outside coverage.
5. Run the project regression tests and `npm run build`.

Last recorded verification: 60 Python tests passed; frontend production build
passed; PostgreSQL and Neo4j were connected; core live API paths returned HTTP
200.

## 11. Remaining work and future phases

### Priority 1 — Full-data graph scoring

The 6,262,620 rows outside the current model graph need a larger, scalable
graph-building and inference pipeline before the existing GNN can score them.
Linear scaling estimates a ~2.35 GB serialized graph artifact for all 6.36M
rows, before build-time intermediates and training memory. The current PC did
not have enough available memory to attempt full-graph training safely.

Plan this as a separate scale-up project: benchmark graph construction, adopt
neighbor sampling or partitioned/distributed training, provision higher-memory
hardware, then re-run temporal evaluation before deploying a replacement model.

### Priority 2 — Stronger model evidence

- Validate on a larger temporal window or independent dataset with more fraud
  examples.
- Audit balance-derived PaySim features and any fraud-aligned synthetic graph
  generation.
- Calibrate GraphSAGE and compare operating points using a validation set large
  enough to support precision/recall estimates.
- Report uncertainty and class counts with every metric table.

### Priority 3 — Production readiness

- Replace the demo login with real authentication and authorization; the
  current token endpoint is a stub and provides no access control.
- Add audit logging, operational monitoring, data retention rules, secrets
  management, backup/restore, and deployment hardening.
- Add analyst workflow controls and review safeguards before using scores in
  real decisions.

## 12. Final review talking points

- FinGraph integrates a complete PaySim ledger with graph-based fraud analysis
  and an investigator workflow.
- The model graph is a 100,000-row sample; the remaining ledger is searchable
  but outside the current GNN/GAT checkpoints.
- Device/IP/merchant/session links are synthetic.
- GraphSAGE is threshold-sensitive, the RF baseline relies strongly on PaySim
  balance patterns, and the model results require broader validation.
- Fraud-ring scores are review leads, and GAT attention is diagnostic. Neither
  should be presented as a confirmed fraud finding or causal explanation.
