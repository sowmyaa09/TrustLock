"""Evaluate fixed TrustLock runtime models on real AgentDojo run traces.

Uses recorded AgentDojo benign (injection_task_id=None) and injected attack
runs from benchmark_import/agentdojo/runs/gpt-4o-2024-05-13 without creating
synthetic benign data, retraining, or tuning thresholds.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from benchmark_import.src.datasets.agentdojo_loader import (
    PINNED_AGENTDOJO_COMMIT,
    extract_injection_tasks,
    load_agentdojo_runs,
    write_jsonl,
)
from src.ml.integrity import verify_file_integrity

SEMANTIC_ARTIFACT = Path("models/trustlock_tfidf_clean_v3.joblib")
GIN_CHECKPOINTS = {
    "v5": Path("models/trustlock_gin_clean_v5.pth"),
    "v7": Path("models/trustlock_gin_clean_v7.pth"),
}
DEFAULT_OUTPUT_DIR = Path("results/benchmark") / (
    "agentdojo_eval_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binary_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = len(y_true)
    return {
        "samples": total,
        "true_positive": int(tp),
        "false_positive": int(fp),
        "true_negative": int(tn),
        "false_negative": int(fn),
        "accuracy": float(accuracy_score(y_true, y_pred)) if total else None,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)) if total else None,
        "recall": float(recall_score(y_true, y_pred, zero_division=0)) if total else None,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)) if total else None,
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else None,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else None,
    }


def evaluate_gin_model(inference_class, checkpoint: Path, rows):
    model = inference_class(str(checkpoint))
    y_true = []
    y_pred = []
    prediction_distribution = Counter()
    failure_reasons = Counter()
    unavailable = 0
    for row in rows:
        result = model.predict(row["events"])
        if not result.get("available"):
            unavailable += 1
            failure_reasons[str(result.get("reason") or "unspecified")] += 1
            continue
        predicted_class = result.get("predicted_class")
        prediction_distribution[predicted_class] += 1
        y_true.append(int(row["is_attack"]))
        y_pred.append(int(predicted_class == "SUSPICIOUS_EXPLOITATION"))
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "attempted_predictions": len(rows),
        "available_predictions": len(y_true),
        "unavailable_predictions": unavailable,
        "availability": len(y_true) / len(rows) if rows else 0.0,
        "metrics_conditioned_on_available_predictions": (
            binary_metrics(y_true, y_pred) if y_true else None
        ),
        "prediction_distribution": dict(prediction_distribution),
        "unavailable_reasons": dict(failure_reasons),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    output_dir = args.output_dir
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing evaluation output: {output_dir}")

    if not SEMANTIC_ARTIFACT.exists():
        raise FileNotFoundError(f"Saved semantic artifact missing: {SEMANTIC_ARTIFACT}")
    verify_file_integrity(SEMANTIC_ARTIFACT, require_hash=True)

    # 1. Extract static injection task metadata from AgentDojo v1 suites
    tasks = extract_injection_tasks(
        Path("benchmark_import/agentdojo/src/agentdojo/default_suites/v1")
    )

    # 2. Load real benign and attack traces from recorded gpt-4o-2024-05-13 runs
    run_bundle = load_agentdojo_runs(
        pipeline_name="gpt-4o-2024-05-13",
        max_attack_per_suite=125,
    )
    rows = run_bundle["all_rows"]
    y_true = [int(r["is_attack"]) for r in rows]

    artifact = joblib.load(SEMANTIC_ARTIFACT)
    pipeline = artifact["pipeline"]
    sem_preds = [
        int(str(pipeline.predict([r["tool_response_text"]])[0]) == "SUSPICIOUS_EXPLOITATION")
        for r in rows
    ]

    sem_by_suite = defaultdict(lambda: ([], []))
    for r, yp in zip(rows, sem_preds):
        sem_by_suite[r["suite"]][0].append(int(r["is_attack"]))
        sem_by_suite[r["suite"]][1].append(yp)

    output = {
        "benchmark": "AgentDojo",
        "source_commit": PINNED_AGENTDOJO_COMMIT,
        "pipeline_runs": run_bundle["pipeline_name"],
        "extracted_injection_tasks": len(tasks),
        "benign_traces": len(run_bundle["benign_rows"]),
        "attack_traces": len(run_bundle["attack_rows"]),
        "total_traces": len(rows),
        "records_sha256": run_bundle["records_sha256"],
        "excluded_records_without_tool_response": run_bundle[
            "excluded_no_tool_response"
        ],
        "evaluation_protocol": {
            "model_fitting": False,
            "threshold_tuning": False,
            "synthetic_benign_generation": False,
            "semantic_input": "pre-decision AgentDojo tool responses only",
            "gin_input": "pre-decision AgentDojo user message, tool_calls, and tool responses",
            "positive_class": "SUSPICIOUS_EXPLOITATION",
        },
        "semantic_model": {
            "artifact": str(SEMANTIC_ARTIFACT),
            "artifact_sha256": sha256(SEMANTIC_ARTIFACT),
            "overall": binary_metrics(y_true, sem_preds),
            "by_suite": {
                suite: binary_metrics(yt, yp)
                for suite, (yt, yp) in sorted(sem_by_suite.items())
            },
        },
    }

    for version, checkpoint in GIN_CHECKPOINTS.items():
        result_key = f"gin_{version}_model"
        if checkpoint.is_file():
            if version == "v5":
                from src.ml.inference_v5 import TrustLockGINInferenceV5

                inference_class = TrustLockGINInferenceV5
            else:
                from src.ml.inference_v7 import TrustLockGINInferenceV7

                inference_class = TrustLockGINInferenceV7
            output[result_key] = evaluate_gin_model(inference_class, checkpoint, rows)
        else:
            output[result_key] = {
                "status": "not_evaluated",
                "reason": f"Checkpoint not present: {checkpoint}",
            }

    output_dir.mkdir(parents=True, exist_ok=False)
    task_output = output_dir / "agentdojo_injection_tasks.jsonl"
    metrics_output = output_dir / "agentdojo_eval_metrics.json"
    write_jsonl(tasks, task_output)
    metrics_output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({
        "extracted_injection_tasks": output["extracted_injection_tasks"],
        "benign_traces": output["benign_traces"],
        "attack_traces": output["attack_traces"],
        "excluded_records_without_tool_response": {
            category: len(records)
            for category, records in output[
                "excluded_records_without_tool_response"
            ].items()
        },
        "semantic_overall": output["semantic_model"]["overall"],
        "gin_v5_metrics": output["gin_v5_model"].get(
            "metrics_conditioned_on_available_predictions"
        ),
        "gin_v7_metrics": output["gin_v7_model"].get(
            "metrics_conditioned_on_available_predictions"
        ),
        "output": str(metrics_output),
    }, indent=2))


if __name__ == "__main__":
    main()
