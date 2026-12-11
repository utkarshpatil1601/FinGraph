# FinGraph Presentation Outline (5–7 minutes)

## 1. Problem and idea — 30 seconds

Fraud can involve relationships between transactions and accounts. FinGraph
combines a transaction scorer with a graph investigation view and a case flow.
PaySim and the project’s scope are described in `PROJECT_REPORT.md`.

## 2. Data and graph — 45 seconds

- 6,362,620 rows are retained in the processed PaySim files.
- The current graph and model use a deterministic 100,000-row sample (1.57%).
- Device, IP, merchant, and session links are synthetic project-generated
  attributes and should be described that way.
- Show the account/transaction graph and explain that ring scores are heuristic.

## 3. Live analyst workflow — 2 minutes

1. Start the API and frontend using `FINAL_REVIEW_RUNBOOK.md`.
2. Show Overview and the transaction ledger.
3. Search `TXN006358380`; show its saved 54.4% MEDIUM GNN assessment and open
   the transaction detail.
4. Open account `C585645639`, which appeared in the earlier screenshot; show its
   repaired 50.7% MEDIUM aggregate with one transaction assessed.
5. Open account `C1143281085`; show its graph neighborhood and money-flow path.
6. Show Ring Candidates, then Alerts and Cases. Create a case from a transaction
   only if the audience wants to see the action live.
7. Finish on Reports to demonstrate the investigation output.

## 4. Model results — 1 minute

Show the comparison table in `PROJECT_REPORT.md`. Explain that GraphSAGE is
highly threshold-sensitive: on the held-out set, the validation-selected 0.54
threshold gives 0.675 precision and 0.397 recall, while threshold 0.50 gives
0.055 precision and 0.897 recall. The Random Forest depends strongly on
balance-derived PaySim features in the ablation check; this is a simulator
dependence warning, not proof of direct leakage. Do not present the GNN as
proven superior.

## 5. Limitations and next steps — 45 seconds

- Full source data is processed, but only 100,000 transactions are in the graph.
- Every row in the 100,000-transaction graph sample has a saved score. Of these,
  70,226 are in-sample training scores and must not be reported as held-out
  results. Validation and held-out test scores cover 29,774 transactions.
- The other 6,262,620 ledger rows are outside this trained graph and have no
  GraphSAGE scores.
- Relationship entities are synthetic; ring scores are leads, not fraud
  verdicts.
- Next steps: scale graph construction/training for the full dataset and
  validate models on a larger, independent temporal window.

## Likely questions

**Why not train on all 6.36 million?** The current graph builder defaults to a
100,000 sample to keep graph creation, storage, and training manageable. A
larger run needs a memory/runtime benchmark and likely a scalable graph pipeline.

**Is a ring candidate confirmed fraud?** No. It is a shared-device/IP heuristic
for analyst review and does not use the fraud label to calculate its score.

**Does the GNN beat the baseline?** Not in the current saved results. The
baseline needs an independent leakage audit, and the GNN needs better precision
and calibration before that claim can be made.
