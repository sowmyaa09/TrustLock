"""Measure V7 checkpoint sensitivity to its class-exclusive high-risk feature."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch_geometric.data import Data

from src.ml.inference_v7 import TrustLockGINInferenceV7
from src.ml.v7_features import CLASS_NAMES, FEATURE_SCHEMA, NODE_FEATURES


def remove_feature_signal(features, feature_index):
    if features.ndim != 2 or not 0 <= feature_index < features.shape[1]:
        raise ValueError("Feature tensor shape or feature index is invalid.")
    counterfactual = features.clone()
    counterfactual[:, feature_index] = 0
    return counterfactual


def predict_record(model, device, record, feature_index=None):
    features = torch.tensor(record["x"], dtype=torch.float32)
    if feature_index is not None:
        features = remove_feature_signal(features, feature_index)
    graph = Data(
        x=features,
        edge_index=torch.tensor(record["edge_index"], dtype=torch.long).reshape(2, -1),
        num_nodes=features.shape[0],
    )
    graph.batch = torch.zeros(graph.num_nodes, dtype=torch.long)
    with torch.no_grad():
        probabilities = torch.softmax(model(graph.to(device)), dim=1)[0]
    if not torch.isfinite(probabilities).all().item():
        raise ValueError(f"Non-finite model output for {record['session_id']}.")
    return int(probabilities.argmax().item())


def score(y_true, y_pred):
    suspicious_index = CLASS_NAMES.index("SUSPICIOUS_EXPLOITATION")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "suspicious_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=[suspicious_index],
                average="macro",
                zero_division=0,
            )
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="dataset/clean_v7/processed/trustlock_graph_dataset.json",
    )
    parser.add_argument("--output")
    args = parser.parse_args()
    dataset_path = Path(args.dataset)
    output_path = (
        Path(args.output)
        if args.output
        else Path("results/v7_shortcut_control")
        / f"model_sensitivity_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
    )
    if output_path.resolve().parent != Path("results/v7_shortcut_control").resolve():
        raise ValueError("V7 sensitivity output is restricted to results/v7_shortcut_control/.")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite {output_path}.")

    records = json.loads(dataset_path.read_text(encoding="utf-8"))
    if any(
        record.get("feature_schema") != FEATURE_SCHEMA
        or tuple(record.get("node_feature_names", ())) != NODE_FEATURES
        for record in records
    ):
        raise ValueError("V7 dataset schema or feature ordering mismatch.")
    test_records = [record for record in records if record["split"] == "test"]
    if not test_records:
        raise ValueError("V7 dataset has no held-out test records.")
    inference = TrustLockGINInferenceV7()
    feature_index = NODE_FEATURES.index("log_high_risk_requests")
    labels = [CLASS_NAMES.index(record["scenario_label"]) for record in test_records]
    baseline = [
        predict_record(inference.model, inference.device, record)
        for record in test_records
    ]
    counterfactual = [
        predict_record(inference.model, inference.device, record, feature_index)
        for record in test_records
    ]
    suspicious_index = CLASS_NAMES.index("SUSPICIOUS_EXPLOITATION")
    suspicious_rows = [
        index for index, label in enumerate(labels) if label == suspicious_index
    ]
    changed_predictions = sum(
        left != right for left, right in zip(baseline, counterfactual)
    )
    result = {
        "experiment": "V7 high-risk feature zero-ablation",
        "dataset": str(dataset_path),
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "checkpoint": inference.checkpoint_path,
        "checkpoint_sha256": inference.checkpoint_sha256,
        "feature_removed": NODE_FEATURES[feature_index],
        "test_graphs": len(test_records),
        "baseline": score(labels, baseline),
        "counterfactual": score(labels, counterfactual),
        "predictions_changed": changed_predictions,
        "suspicious_graphs": len(suspicious_rows),
        "suspicious_predictions_changed": sum(
            baseline[index] != counterfactual[index] for index in suspicious_rows
        ),
        "interpretation": (
            "Single-feature input sensitivity only; no dataset or checkpoint was "
            "modified, and this is not evidence of research improvement."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
