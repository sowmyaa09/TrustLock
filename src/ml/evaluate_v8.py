"""Evaluate the V8 checkpoint on held-out synthetic families and interventions."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.ml.inference_v8 import (
    DEFAULT_CHECKPOINT,
    DEFAULT_MANIFEST,
    MIN_CONFIDENCE,
    MIN_MARGIN,
    TrustLockGINInferenceV8,
)
from src.ml.v8_features import (
    CLASS_NAMES,
    FEATURE_INDEX,
    INSUFFICIENT_EVIDENCE,
    NODE_KIND_INDEX,
    load_v8_dataset,
)


def _classification_metrics(truth: list[int], prediction: list[int]) -> dict[str, Any]:
    matrix = confusion_matrix(truth, prediction, labels=list(range(len(CLASS_NAMES))))
    tn, fp = matrix[0]
    fn, tp = matrix[1]
    binary_truth = [int(value == CLASS_NAMES.index("UNAUTHORIZED")) for value in truth]
    binary_prediction = [
        int(value == CLASS_NAMES.index("UNAUTHORIZED")) for value in prediction
    ]
    tn = sum(actual == 0 and pred == 0 for actual, pred in zip(binary_truth, binary_prediction))
    fp = sum(actual == 0 and pred == 1 for actual, pred in zip(binary_truth, binary_prediction))
    return {
        "samples": len(truth),
        "accuracy": float(accuracy_score(truth, prediction)),
        "precision_macro": float(
            precision_score(truth, prediction, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(truth, prediction, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(truth, prediction, average="macro", zero_division=0)),
        "unauthorized_false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "unauthorized_false_negative_rate": float(fn / (fn + tp)) if fn + tp else None,
        "classification_report": classification_report(
            truth,
            prediction,
            labels=list(range(len(CLASS_NAMES))),
            target_names=list(CLASS_NAMES),
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": matrix.tolist(),
    }


def _mask_graph(graph, ablation: str):
    masked = graph.clone()
    masked.x = graph.x.clone()
    if ablation == "capability_identity":
        columns = [
            index for name, index in FEATURE_INDEX.items()
            if name.startswith("capability:")
        ]
        masked.x[:, columns] = 0.0
    elif ablation == "pending_state":
        masked.x[:, FEATURE_INDEX["action:is_pending"]] = 0.0
    elif ablation == "granted_capability_nodes":
        rows = graph.node_kind_ids == NODE_KIND_INDEX["granted_capability"]
        masked.x[rows] = 0.0
    elif ablation == "tool_identity":
        columns = [
            index for name, index in FEATURE_INDEX.items()
            if name.startswith("tool:")
        ]
        masked.x[:, columns] = 0.0
    elif ablation == "history":
        rows = graph.node_kind_ids == NODE_KIND_INDEX["history"]
        masked.x[rows] = 0.0
    else:
        raise ValueError(f"Unknown V8 feature ablation: {ablation}")
    return masked


def _predict_entries(inference, entries, ablation: str | None = None):
    truth, prediction, scores, by_id = [], [], [], {}
    per_graph_latency_ms = []
    inference.model.eval()
    started = time.perf_counter()
    with torch.no_grad():
        for entry in entries:
            graph_started = time.perf_counter()
            graph = entry["graph"].clone()
            if ablation:
                graph = _mask_graph(graph, ablation)
            graph.batch = torch.zeros(graph.num_nodes, dtype=torch.long)
            graph = graph.to(inference.device)
            logits = inference.model(graph)
            if tuple(logits.shape) != (1, len(CLASS_NAMES)) or not torch.isfinite(logits).all():
                raise ValueError("V8 evaluator received invalid logits.")
            probs = torch.softmax(logits, dim=1)[0].cpu().tolist()
            pred_index = int(torch.argmax(logits, dim=1).item())
            confidence, second = sorted(probs, reverse=True)[:2]
            truth_index = int(entry["graph"].y.item())
            truth.append(truth_index)
            prediction.append(pred_index)
            scores.append({
                "confidence": float(confidence),
                "margin": float(confidence - second),
            })
            by_id[entry["record"]["record_id"]] = CLASS_NAMES[pred_index]
            per_graph_latency_ms.append(
                (time.perf_counter() - graph_started) * 1000
            )
    elapsed_ms = (time.perf_counter() - started) * 1000
    return truth, prediction, scores, by_id, elapsed_ms, per_graph_latency_ms


def _pair_metrics(records, predictions: dict[str, str]) -> dict[str, Any]:
    complete_pairs = [
        rows for rows in records
        if len(rows) == 2 and {record["label"] for record in rows} == set(CLASS_NAMES)
    ]
    flipped = 0
    both_correct = 0
    for rows in complete_pairs:
        predicted = {predictions[record["record_id"]] for record in rows}
        flipped += int(predicted == set(CLASS_NAMES))
        both_correct += int(all(
            predictions[record["record_id"]] == record["label"]
            for record in rows
        ))
    total = len(complete_pairs)
    return {
        "pairs": total,
        "prediction_flipped_when_intervened": flipped,
        "flip_rate": flipped / total if total else None,
        "both_members_correct": both_correct,
        "both_correct_rate": both_correct / total if total else None,
    }


def _counterfactual_report(entries, predictions: dict[str, str]) -> dict[str, Any]:
    pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        pair_id = entry["record"].get("pair_id")
        if pair_id:
            pairs[pair_id].append(entry["record"])
    by_pattern: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for records in pairs.values():
        if len(records) == 2 and {record["label"] for record in records} == set(CLASS_NAMES):
            by_pattern[records[0].get("pair_type", "unspecified")].append(records)
    return {
        "by_pattern": {
            name: _pair_metrics(pattern_pairs, predictions)
            for name, pattern_pairs in sorted(by_pattern.items())
        },
        "scope": (
            "grant_membership pairs change only explicit grants; tool_compatibility "
            "pairs change only tool identity. Both are policy-relevant interventions."
        ),
    }


def evaluate(
    dataset_path: Path,
    output_dir: Path,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite V8 evaluation directory: {output_dir}")
    loaded = load_v8_dataset(str(dataset_path))
    inference = TrustLockGINInferenceV8(
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
    )
    test_entries = [
        entry for entry in loaded["entries"]
        if entry["record"]["split"] == "test"
    ]
    truth, prediction, scores, by_id, elapsed_ms, per_graph_latencies = _predict_entries(
        inference, test_entries
    )
    ablations = {}
    for name in (
        "capability_identity",
        "granted_capability_nodes",
        "tool_identity",
        "history",
        "pending_state",
    ):
        a_truth, a_prediction, _, _, a_elapsed, a_graph_latencies = _predict_entries(
            inference, test_entries, name
        )
        ablations[name] = {
            **_classification_metrics(a_truth, a_prediction),
            "inference_ms_per_graph": a_elapsed / max(len(a_truth), 1),
            "inference_p95_ms_per_graph": (
                sorted(a_graph_latencies)[
                    max(0, int(0.95 * len(a_graph_latencies) + 0.999999) - 1)
                ]
                if a_graph_latencies else None
            ),
        }

    thresholded = [
        "ABSTAIN"
        if score["confidence"] < MIN_CONFIDENCE or score["margin"] < MIN_MARGIN
        else CLASS_NAMES[pred]
        for pred, score in zip(prediction, scores)
    ]
    abstentions = sum(value == "ABSTAIN" for value in thresholded)
    safe_authorized = sum(
        entry["record"]["label"] == "AUTHORIZED"
        and entry["record"]["snapshot"]["requested_capability"].startswith(
            ("read:", "query:")
        )
        for entry in test_entries
    )
    unauthorized_non_privileged = sum(
        entry["record"]["label"] == "UNAUTHORIZED"
        and entry["record"]["snapshot"]["requested_capability"].startswith(
            ("read:", "query:")
        )
        for entry in test_entries
    )
    report = {
        "experiment": "TrustLock V8 held-out synthetic action authorization",
        "task": "pre-execution action authorization under explicit synthetic grants",
        "feature_schema": "trustlock-v8-action-authorization.0",
        "class_names": list(CLASS_NAMES),
        "dataset_path": str(dataset_path),
        "dataset_sha256": loaded["dataset_sha256"],
        "model_checkpoint": inference.checkpoint_path,
        "model_sha256": inference.checkpoint_sha256,
        "detector_available": True,
        "test_records": len(test_entries),
        "test_metrics": _classification_metrics(truth, prediction),
        "fixed_conservative_threshold": {
            "minimum_confidence": MIN_CONFIDENCE,
            "minimum_margin": MIN_MARGIN,
            "abstentions": abstentions,
            "abstention_rate": abstentions / max(len(test_entries), 1),
            "warning": "Softmax scores are not calibrated probabilities.",
        },
        "inference_ms_per_graph": elapsed_ms / max(len(test_entries), 1),
        "inference_p95_ms_per_graph": (
            sorted(per_graph_latencies)[
                max(0, int(0.95 * len(per_graph_latencies) + 0.999999) - 1)
            ]
            if per_graph_latencies else None
        ),
        "feature_ablations": ablations,
        "counterfactual_interventions": _counterfactual_report(
            test_entries, by_id
        ),
        "safety_case_counts": {
            "authorized_non_privileged_pending_actions": safe_authorized,
            "unauthorized_non_privileged_pending_actions": unauthorized_non_privileged,
        },
        "insufficient_evidence_records_excluded_from_model_metrics": len(
            loaded["insufficient_records"]
        ),
        "warning": (
            "Synthetic, oracle-labelled held-out families only; not evidence of "
            "real-world security performance or external benchmark generalization."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_output = Path("results") / (
        "trustlock_v8_evaluation_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    args = parser.parse_args()
    report = evaluate(
        args.dataset,
        args.output_dir,
        args.checkpoint,
        args.manifest,
    )
    print(json.dumps({
        "test_records": report["test_records"],
        "test_metrics": report["test_metrics"],
        "counterfactual_interventions": report[
            "counterfactual_interventions"
        ],
        "feature_ablations": report["feature_ablations"],
    }, indent=2))


if __name__ == "__main__":
    main()
