"""Leakage diagnostic: re-fit the RF without balance-derived feature groups."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_GRAPH = ROOT / "data" / "graphs" / "fingraph_train.pt"
TEST_GRAPH = ROOT / "data" / "graphs" / "fingraph_test.pt"
MODEL_PATH = ROOT / "models" / "baseline_random_forest_phase2.joblib"
FEATURE_PATH = ROOT / "results" / "baseline_phase2_feature_columns.json"
OUTPUT_PATH = ROOT / "reports" / "rf_balance_feature_ablation.json"

BALANCE_DERIVED = {
    "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
    "orig_balance_change", "dest_balance_change", "amount_to_orig_balance",
}


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    predicted = p >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": 0.5,
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "test_rows": int(len(y)), "test_fraud": int(y.sum()),
    }


def main() -> None:
    features = json.loads(FEATURE_PATH.read_text(encoding="utf-8"))
    train = torch.load(TRAIN_GRAPH, map_location="cpu", weights_only=False)["transaction"]
    test = torch.load(TEST_GRAPH, map_location="cpu", weights_only=False)["transaction"]
    train_x = train.x.cpu().numpy()
    train_y = train.y.cpu().numpy().astype(int)
    test_mask = test.test_mask.cpu().numpy().astype(bool)
    test_x = test.x.cpu().numpy()[test_mask]
    test_y = test.y.cpu().numpy()[test_mask].astype(int)

    baseline = joblib.load(MODEL_PATH)
    result = {
        "method": "Same sampled temporal train/test rows; threshold held at 0.50.",
        "test_period": "steps 379-741",
        "baseline_saved_model": metrics(test_y, baseline.predict_proba(test_x)[:, 1]),
        "ablations": {},
        "feature_importance_top": [],
        "caveat": (
            "Retrospective diagnostic on the existing 100k sample, not a new independent dataset. "
            "Balance features may encode PaySim simulator behavior; removing them is a sensitivity "
            "test, not proof of label leakage."
        ),
    }

    params = baseline.get_params()
    params["n_jobs"] = 2
    for name, excluded in [
        ("without_derived_balance_features", {"orig_balance_change", "dest_balance_change", "amount_to_orig_balance"}),
        ("without_any_balance_features", BALANCE_DERIVED),
    ]:
        selected = [i for i, feature in enumerate(features) if feature not in excluded]
        model = RandomForestClassifier(**params)
        model.fit(train_x[:, selected], train_y)
        result["ablations"][name] = {
            "excluded_features": sorted(excluded),
            "feature_count": len(selected),
            **metrics(test_y, model.predict_proba(test_x[:, selected])[:, 1]),
        }
        print(f"{name}: {result['ablations'][name]}", flush=True)
        del model

    importance_path = ROOT / "reports" / "baseline_phase2_feature_importance.csv"
    if importance_path.exists():
        import pandas as pd
        frame = pd.read_csv(importance_path).head(10)
        result["feature_importance_top"] = frame.to_dict(orient="records")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved audit to {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
