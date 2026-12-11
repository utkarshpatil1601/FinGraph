from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from gat_evaluation import (
    calculate_ranking_metrics,
    calculate_threshold_metrics,
    load_evaluation_graph,
    load_gat_model,
    predict_mask,
)


ROOT = Path(__file__).resolve().parents[2]
TEST_GRAPH_PATH = ROOT / "data/graphs/fingraph_test.pt"
CHECKPOINT_PATH = ROOT / "saved_models/gat_fraud.pt"
THRESHOLD_PATH = ROOT / "results/gat_selected_threshold.json"
OUTPUT_PATH = ROOT / "results/gat_test_results.json"
PREDICTIONS_PATH = ROOT / "reports/gat_test_predictions.csv"


def main():
    if OUTPUT_PATH.exists() or PREDICTIONS_PATH.exists():
        raise FileExistsError(
            "GAT test evaluation output already exists. Refusing to evaluate "
            "the test set again or overwrite its results."
        )
    for required in (CHECKPOINT_PATH, THRESHOLD_PATH):
        if not required.exists():
            raise FileNotFoundError(f"Required GAT evaluation artifact not found: {required}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    selected = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    if selected.get("test_set_used") is not False:
        raise ValueError("Threshold artifact does not confirm validation-only selection")
    if selected.get("checkpoint_best_epoch") != checkpoint.get("best_epoch"):
        raise ValueError("Selected threshold belongs to a different GAT checkpoint")

    threshold = float(selected["threshold"])
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Selected GAT threshold must be a probability in [0, 1]")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_data, test_mask = load_evaluation_graph(
        TEST_GRAPH_PATH,
        checkpoint,
        "test_mask",
        device,
    )
    model = load_gat_model(checkpoint, test_data, device)
    test_indices, labels, probabilities = predict_mask(model, test_data, test_mask)

    threshold_metrics = calculate_threshold_metrics(labels, probabilities, threshold)
    ranking_metrics = calculate_ranking_metrics(labels, probabilities)
    transaction_ids = np.asarray(test_data["transaction"].transaction_id, dtype=object)[test_indices]
    steps = test_data["transaction"].step[test_mask].cpu().numpy()

    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PREDICTIONS_PATH.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["transaction_id", "step", "is_fraud", "fraud_probability", "prediction"])
        for transaction_id, step, label, probability in zip(
            transaction_ids,
            steps,
            labels,
            probabilities,
        ):
            writer.writerow([
                transaction_id,
                int(step),
                int(label),
                float(probability),
                int(probability >= threshold),
            ])

    results = {
        "model": "FinGraph GAT",
        "best_epoch": int(checkpoint["best_epoch"]),
        "best_validation_pr_auc": float(checkpoint["best_val_pr_auc"]),
        "threshold": threshold,
        "threshold_selection_source": str(THRESHOLD_PATH),
        "test_transactions": int(len(labels)),
        "test_fraud": int((labels == 1).sum()),
        "test_genuine": int((labels == 0).sum()),
        "metrics_at_validation_selected_threshold": threshold_metrics,
        "threshold_independent_metrics": ranking_metrics,
        "test_evaluated_once": True,
        "predictions_path": str(PREDICTIONS_PATH),
    }
    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        json.dump(results, output_file, indent=2)

    print("Validation-selected threshold:", threshold)
    print("Test metrics:", threshold_metrics)
    print("Threshold-independent metrics:", ranking_metrics)
    print("Test result:", OUTPUT_PATH)
    print("Transaction predictions:", PREDICTIONS_PATH)
    print("Test evaluation completed; the script now refuses repeat runs.")


if __name__ == "__main__":
    main()