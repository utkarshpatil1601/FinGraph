"""Resumably import every PaySim row into the PostgreSQL transaction ledger."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import select

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.db.postgres import SessionLocal  # noqa: E402
from app.models.entities import Transaction  # noqa: E402


DATA_PATH = ROOT / "data" / "processed" / "paysim_engineered.csv"
COLUMNS = [
    "transaction_id",
    "type",
    "amount",
    "nameOrig",
    "nameDest",
    "step",
    "isFraud",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream the complete engineered PaySim dataset into PostgreSQL."
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=10_000,
        help="Rows per resumable database transaction (default: 10000).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional row limit for a small import check.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.chunk_size < 1 or args.chunk_size > 50_000:
        raise ValueError("--chunk-size must be between 1 and 50000")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Engineered PaySim data not found: {DATA_PATH}")

    inserted = 0
    skipped = 0
    scanned = 0

    # Each chunk commits independently. If interrupted, rerunning safely skips
    # references already present and continues through the source file.
    with SessionLocal() as db:
        for frame in pd.read_csv(
            DATA_PATH,
            usecols=COLUMNS,
            dtype={"transaction_id": str},
            chunksize=args.chunk_size,
        ):
            if args.limit is not None:
                remaining = args.limit - scanned
                if remaining <= 0:
                    break
                frame = frame.iloc[:remaining]
            if frame.empty:
                break

            refs = frame["transaction_id"].astype(str).tolist()
            existing = set(
                db.scalars(
                    select(Transaction.transaction_ref).where(
                        Transaction.transaction_ref.in_(refs)
                    )
                ).all()
            )

            mappings = [
                {
                    "transaction_ref": str(row.transaction_id),
                    "transaction_type": str(row.type),
                    "amount": float(row.amount),
                    "sender_account": str(row.nameOrig),
                    "receiver_account": str(row.nameDest),
                    "transaction_step": int(row.step),
                    "is_fraud": bool(row.isFraud),
                }
                for row in frame.itertuples(index=False)
                if str(row.transaction_id) not in existing
            ]

            if mappings:
                db.bulk_insert_mappings(Transaction, mappings)
                db.commit()

            scanned += len(frame)
            inserted += len(mappings)
            skipped += len(frame) - len(mappings)
            print(
                f"Scanned {scanned:,}; inserted {inserted:,}; "
                f"already present {skipped:,}.",
                flush=True,
            )

            if args.limit is not None and scanned >= args.limit:
                break

    print("PaySim ledger import complete.")
    print(f"Rows scanned: {scanned:,}")
    print(f"Rows inserted: {inserted:,}")
    print(f"Rows already present: {skipped:,}")


if __name__ == "__main__":
    main()
