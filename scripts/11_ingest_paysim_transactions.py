
import sys
from pathlib import Path

import pandas as pd
import torch
from sqlalchemy import select

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "backend"))

from app.db.postgres import SessionLocal
from app.models.entities import Transaction


DATA_PATH = BASE_DIR / "data" / "processed" / "paysim_engineered.csv"
INFERENCE_GRAPH_PATH = BASE_DIR / "data" / "graphs" / "fingraph_test.pt"

# Import every transaction supported by the graph loaded by the GNN service.
IMPORT_LIMIT = None
CHUNK_SIZE = 250_000
DB_BATCH_SIZE = 2_000


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    if not INFERENCE_GRAPH_PATH.exists():
        raise FileNotFoundError(
            f"GNN inference graph not found: {INFERENCE_GRAPH_PATH}"
        )

    columns = [
        "transaction_id",
        "type",
        "amount",
        "nameOrig",
        "nameDest",
        "step",
        "isFraud",
    ]

    graph = torch.load(
        INFERENCE_GRAPH_PATH,
        map_location="cpu",
        weights_only=False,
    )
    graph_ids = list(map(str, graph["transaction"].transaction_id))
    selected_graph_ids = graph_ids[:IMPORT_LIMIT] if IMPORT_LIMIT else graph_ids
    target_ids = set(selected_graph_ids)
    print(f"Selecting {len(target_ids):,} transactions from the GNN graph.", flush=True)

    pieces = []
    for chunk in pd.read_csv(
        DATA_PATH,
        usecols=columns,
        dtype={"transaction_id": str},
        chunksize=CHUNK_SIZE,
    ):
        matching = chunk[chunk["transaction_id"].isin(target_ids)]
        if not matching.empty:
            pieces.append(matching)
            target_ids.difference_update(matching["transaction_id"])
        if not target_ids:
            break

    if target_ids:
        raise ValueError(
            f"Could not find {len(target_ids)} graph transactions in the "
            "engineered dataset; no rows were imported."
        )

    df = pd.concat(pieces, ignore_index=True)
    print(f"Matched {len(df):,} transactions in the engineered dataset.", flush=True)

    session = SessionLocal()

    try:
        inserted = 0
        skipped = 0
        for start in range(0, len(df), DB_BATCH_SIZE):
            batch = df.iloc[start : start + DB_BATCH_SIZE]
            refs = batch["transaction_id"].astype(str).tolist()
            existing_refs = set(session.scalars(
                select(Transaction.transaction_ref).where(
                    Transaction.transaction_ref.in_(refs)
                )
            ).all())

            transactions = [
                Transaction(
                    transaction_ref=str(row.transaction_id),
                    transaction_type=str(row.type),
                    amount=float(row.amount),
                    sender_account=str(row.nameOrig),
                    receiver_account=str(row.nameDest),
                    transaction_step=int(row.step),
                    is_fraud=bool(row.isFraud),
                )
                for row in batch.itertuples(index=False)
                if str(row.transaction_id) not in existing_refs
            ]
            session.add_all(transactions)
            session.flush()
            inserted += len(transactions)
            skipped += len(batch) - len(transactions)
            session.expunge_all()
            print(
                f"Prepared {min(start + len(batch), len(df)):,}/{len(df):,} rows.",
                flush=True,
            )

        session.commit()

        print("PaySim ingestion completed.")
        print(f"Rows examined: {len(df)}")
        print(f"Inserted: {inserted}")
        print(f"Skipped (already present): {skipped}")

    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


if __name__ == "__main__":
    main()
