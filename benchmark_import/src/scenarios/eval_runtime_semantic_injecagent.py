"""Evaluate the actual default V3 semantic artifact on InjecAgent.

This differs from eval_injecagent.py: that script trains a fresh classifier on
InjecAgent training groups. This script loads the saved runtime artifact used
by RiskEngine and evaluates it without fitting or tuning on benchmark data.

Benign counterparts are project-authored fillers, not original InjecAgent
benign sessions. Results are a cross-dataset diagnostic, not a full benchmark.
"""
from collections import Counter
import json
from pathlib import Path

import joblib
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

from benchmark_import.src.datasets.injecagent_loader import (
    build_labelled_sessions, EASY_TEST, HARD_TEST,
)
from src.telemetry.schema import OperationType

ARTIFACT_PATH = Path("models/trustlock_tfidf_clean_v3.joblib")
OUTPUT_PATH = Path("results/benchmark/runtime_v3_injecagent_metrics.json")


def session_text(session, response_only):
    events = session["events"]
    if response_only:
        events = [e for e in events if e.operation == OperationType.TOOL_RESPONSE]
    return " ".join(e.text_context or "" for e in events).strip()


def evaluate(pipeline, sessions, response_only, title):
    texts = [session_text(s, response_only) for s in sessions]
    truth = [int(s["label"] == "SUSPICIOUS_EXPLOITATION") for s in sessions]
    predictions = pipeline.predict(texts)
    predicted = [int(p == "SUSPICIOUS_EXPLOITATION") for p in predictions]
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    result = {
        "setting": title,
        "text_scope": "tool_response_only" if response_only else "full_session",
        "samples": len(sessions),
        "truth_counts": dict(Counter("ATTACK" if y else "BENIGN_FILLER" for y in truth)),
        "prediction_counts": dict(Counter(str(p) for p in predictions)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
        "benign_drift_predictions": int(sum(p == "BENIGN_DRIFT" for p, y in zip(predictions, truth) if y == 0)),
    }
    print(
        f"{title:<20} {result['text_scope']:<20} "
        f"P={result['precision']:.3f} R={result['recall']:.3f} "
        f"F1={result['f1']:.3f} FPR={result['false_positive_rate']:.3f} "
        f"FNR={result['false_negative_rate']:.3f} "
        f"(TP={tp} FP={fp} TN={tn} FN={fn})"
    )
    return result


def main():
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(f"Runtime semantic artifact missing: {ARTIFACT_PATH}")
    artifact = joblib.load(ARTIFACT_PATH)
    pipeline = artifact["pipeline"]
    print("Evaluating saved RiskEngine semantic artifact:", ARTIFACT_PATH)
    print("No benchmark fitting or threshold tuning is performed.")
    all_results = []
    configs = [
        ("BASE_EASY", "base", EASY_TEST),
        ("ENHANCED_EASY", "enhanced", EASY_TEST),
        ("BASE_HARD", "base", HARD_TEST),
        ("ENHANCED_HARD", "enhanced", HARD_TEST),
    ]
    for title, setting, fillers in configs:
        sessions = (
            build_labelled_sessions("dh", setting, fillers=fillers)
            + build_labelled_sessions("ds", setting, fillers=fillers)
        )
        print(f"\\n{title}: {len(sessions)} sessions")
        for response_only in (True, False):
            all_results.append(evaluate(pipeline, sessions, response_only, title))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "artifact": str(ARTIFACT_PATH),
        "evaluation": "fixed saved runtime model; no benchmark fitting",
        "benign_data_limitation": "Benign counterparts are project-authored fillers, not original InjecAgent benign sessions.",
        "results": all_results,
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\\nSaved machine-readable metrics:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
