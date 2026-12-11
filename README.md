# FinGraph

FinGraph is a PaySim-based fraud intelligence and investigation application. It
combines a transaction ledger, graph-based risk scoring, relationship
exploration, money-flow tracing, heuristic ring candidates, alerts, cases, and
reports.

![FinGraph system architecture](reports/FinGraph_System_Architecture.png)

## Current scope

- The PaySim ledger contains **6,362,620 transactions** in the processed data
  and PostgreSQL.
- GraphSAGE and GAT use a deterministic **100,000-transaction graph sample**
  (seed 42). The remaining 6,262,620 ledger rows are outside the current model
  graph and cannot be scored by these checkpoints.
- All 100,000 graph-sample transactions currently have saved GraphSAGE scores.
  Training-period scores are in-sample; use validation and test scores for
  out-of-sample evaluation.
- Device, IP, merchant, and session relationships are project-generated, not
  original PaySim observations.
- Fraud-ring scores are heuristic review leads. GAT attention is diagnostic,
  not causal evidence. This is a final-project implementation, not a production
  decision system.

See [the full project plan](reports/FULL_PROJECT_PLAN.md),
[the project report](reports/PROJECT_REPORT.md), and the
[final review runbook](reports/FINAL_REVIEW_RUNBOOK.md).

## Architecture

| Component | Responsibility |
|---|---|
| React + Vite | Analyst dashboard and investigation UI |
| FastAPI | REST APIs for ledger, scoring, graph, alerts, cases, and reports |
| PostgreSQL | Full transaction ledger and application records |
| Neo4j | Relationship, neighborhood, money-flow, and ring queries |
| PyTorch Geometric | Heterogeneous graph and GraphSAGE/GAT experiments |
| Random Forest | Non-graph baseline for model comparison |

## Data and model workflow

1. Place the original PaySim CSV in `data/raw/`. The original file is kept
   separate from engineered output.
2. Run the preprocessing and relationship scripts in order:
   `scripts/01_eda.py`, `02_preprocess.py`,
   `03_generate_relationships.py`, and `04_merge_fingraph_dataset.py`.
3. Train/evaluate the baseline with `scripts/05_train_baseline.py`,
   `06_evaluate_baseline.py`, and `08_compare_models.py`.
4. Build temporal graph snapshots with
   `python graph/build_temporal_graphs.py --sample-size 100000 --seed 42`.
5. Train GraphSAGE with `python model/gnn/train.py`; use the GNN evaluation and
   threshold-analysis scripts under `model/gnn/` for validation and test
   results.
6. The GAT experiment and explanation artifacts are created by the GAT scripts
   under `model/gnn/`.
7. Use the scripts in `scripts/12_...` through `scripts/18_...` for full-ledger
   ingestion, graph coverage, saved assessments, and model audit tasks.

The raw data, processed CSVs, graph tensors, model checkpoints, and generated
prediction tables are intentionally excluded from GitHub. Generate them from
the source data and scripts before running model-backed features. The graph
builder defaults to 100,000 rows because full-graph training was not feasible
with the available memory on the development PC.

## Setup

### 1. Install Python dependencies

Use a Python version supported by the installed PyTorch and PyTorch Geometric
releases. From the repository root:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure local services

Copy `.env.example` to `.env`, then set the local PostgreSQL and Neo4j
connection values. `.env` is ignored by Git; do not commit real credentials.
PostgreSQL and Neo4j must be running before using the API. Apply database
migrations from the repository root:

```powershell
Copy-Item .env.example .env
# Edit .env with your local database credentials
python -m alembic upgrade head
```

### 3. Start the API

```powershell
python -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

Check API health at `http://127.0.0.1:8000/api/v1/health` and database health at
`http://127.0.0.1:8000/api/v1/health/database`.

### 4. Start the frontend

In another terminal:

```powershell
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Open the Vite URL printed in the terminal, normally
`http://127.0.0.1:5173`. The development server proxies `/api` to FastAPI.

## Useful project commands

```powershell
# Build the temporal graph snapshots
python graph/build_temporal_graphs.py --sample-size 100000 --seed 42

# Run the API and database tests
pytest -q

# Build the production frontend
cd frontend
npm run build
```

Model-backed endpoints require generated graph snapshots and model checkpoints
under `data/graphs/` and `saved_models/`. Those files are excluded from GitHub
because they are generated artifacts.

## Security and project limitations

- The included login endpoint is a demo stub, not real authentication or access
  control.
- The current GNN/GAT graph covers only 100,000 transactions. Full-data graph
  training requires a scalable graph pipeline and higher-memory hardware.
- The Random Forest result is unusually strong and depends heavily on PaySim
  balance features. Validate on a larger independent time period before making
  model-quality claims.
- Synthetic entity relationships and heuristic ring scores must be disclosed
  as such in demonstrations and reports.

See [the complete project plan](reports/FULL_PROJECT_PLAN.md) for phase status,
evaluation details, acceptance checks, and prioritized future work.
