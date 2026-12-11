# FinGraph Final Review Runbook

## Before the demo

Start the API from the repository root:

```powershell
venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

In a second terminal, start the frontend:

```powershell
cd frontend
npm run dev -- --host 127.0.0.1
```

Open the Vite URL printed by the frontend (usually `http://127.0.0.1:5173`).
Confirm `http://127.0.0.1:8000/api/v1/health/database` reports both PostgreSQL
and Neo4j as `connected` before presenting graph features.

## Suggested walkthrough

1. **Overview:** show the dashboard and application navigation.
2. **Transaction:** search for `TXN006358380`. This saved assessment is 54.4%
   MEDIUM; the PaySim label is fraud. Open the transaction detail to show its
   assessment and explanation. Treat the label as the dataset's reference label,
   not a live operational verdict.
3. **Account risk:** open `C585645639`, the account from the earlier screenshot.
   It now shows a MEDIUM account risk of 50.7% with 1 of 1 transactions assessed.
4. **Account and graph:** open account `C1143281085`, or enter it in Network &
   Rings. Its live graph check returned a 7-node, 6-edge neighborhood and one
   recorded money-flow path.
5. **Ring candidates:** switch to Fraud Ring Candidates. The returned score is
   a heuristic lead score, not a fraud probability or confirmation of a ring.
6. **Investigation:** show Alerts and Cases, then open a case or create one from
   the transaction page. The cases list now includes three seeded, pending
   PaySim review examples. Finish with Reports if time allows.

## Scope to explain honestly

- All 6,362,620 PaySim rows are present in the raw, processed, and PostgreSQL
  transaction ledger. The graph and trained GNN cover a deterministic
  100,000-row sample (about 1.57%). Use the ledger's model-coverage filter to
  show only scoreable transactions when demonstrating GNN scoring.
- All 100,000 rows in the current GNN graph sample now have saved scores:
  70,226 in-sample training scores, 15,321 validation scores, and 14,453
  held-out test scores. Explain that only validation and test scores are
  out-of-sample; training scores should not be used as model-quality evidence.
- The Transactions page opens on scored, graph-supported rows. Search still
  finds any ledger row; an outside-graph result is labeled and cannot be scored
  by the current checkpoint.
- The remaining 6,262,620 ledger transactions are outside this trained graph
  and cannot be scored by this checkpoint. They remain in the searchable ledger.
- The fraud-ring score is heuristic. Device, IP, merchant, and session links are
  synthetic relationships generated for this project.
- This is a final-project implementation, not a production fraud decision
  system. The saved model comparison shows the GNN needs further evaluation.
