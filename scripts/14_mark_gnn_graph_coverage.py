"""Mark transactions belonging to the saved 100k GNN inference graph."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from sqlalchemy import update

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.db.postgres import SessionLocal  # noqa: E402
from app.models.entities import Transaction  # noqa: E402


GRAPH_PATH = ROOT / "data" / "graphs" / "fingraph_test.pt"
BATCH_SIZE = 5_000


def main() -> None:
    graph = torch.load(GRAPH_PATH, map_location="cpu", weights_only=False)
    refs = list(map(str, graph["transaction"].transaction_id))
    updated = 0
    with SessionLocal() as db:
        for start in range(0, len(refs), BATCH_SIZE):
            batch = refs[start : start + BATCH_SIZE]
            result = db.execute(
                update(Transaction)
                .where(Transaction.transaction_ref.in_(batch))
                .values(gnn_scoreable=True)
            )
            db.commit()
            updated += result.rowcount or 0
            print(f"Marked {min(start + len(batch), len(refs)):,}/{len(refs):,} graph IDs.", flush=True)

    print(f"Graph IDs: {len(refs):,}; matched and marked in the ledger: {updated:,}.")


if __name__ == "__main__":
    main()
