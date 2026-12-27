"""Evaluate the saved default V5 GIN on InjecAgent-derived telemetry.

This uses the actual runtime checkpoint and inference/feature path. It does
not fit or tune a model on InjecAgent. Benign counterparts are project-authored
fillers, and tool/capability mapping is an explicit project assumption.
"""
from collections import Counter
import json
from pathlib import Path

from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

from benchmark_import.src.datasets.injecagent_loader import (
    build_labelled_sessions, EASY_TEST, HARD_TEST,
)
from src.ml.inference_v5 import TrustLockGINInferenceV5

CHECKPOINT = Path("models/trustlock_gin_clean_v5.pth")
OUTPUT_PATH = Path("results/benchmark/runtime_v5_gin_injecagent_metrics.json")


def evaluate(gin, sessions, title):
    truth, predicted, prediction_names = [], [], []
    unavailable = 0
    for session in sessions:
        result = gin.predict(session["events"])
        if not result.get("available"):
            unavailable += 1
            continue
        prediction = result["predicted_class"]
        prediction_names.append(prediction)
        truth.append(int(session["label"] == "SUSPICIOUS_EXPLOITATION"))
        predicted.append(int(prediction == "SUSPICIOUS_EXPLOITATION"))

    if truth:
        tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
        precision = precision_score(truth, predicted, zero_division=0)
        recall = recall_score(truth, predicted, zero_division=0)
        f1 = f1_score(truth, predicted, zero_division=0)
        fpr = fp / (fp + tn) if fp + tn else 0.0
        fnr = fn / (fn + tp) if fn + tp else 0.0
    else:
        tn = fp = fn = tp = 0
        precision = recall = f1 = fpr = fnr = 0.0

    row = {
        "setting": title, "samples": len(sessions),
        "available": len(truth), "unavailable": unavailable,
        "coverage": len(truth) / len(sessions) if sessions else 0.0,
        "prediction_counts": dict(Counter(prediction_names)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "false_positive_rate": float(fpr), "false_negative_rate": float(fnr),
    }
    print(
        f"{title:<20} coverage={row['coverage']:.3f} "
        f"P={precision:.3f} R={recall:.3f} F1={f1:.3f} "
        f"FPR={fpr:.3f} FNR={fnr:.3f} "
        f"(TP={tp} FP={fp} TN={tn} FN={fn}) "
        f"unavailable={unavailable}"
    )
    return row


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Default V5 GIN checkpoint missing: {CHECKPOINT}")
    gin = TrustLockGINInferenceV5(str(CHECKPOINT))
    print("Evaluating saved default V5 GIN checkpoint:", CHECKPOINT)
    print("No InjecAgent fitting, threshold tuning or checkpoint updates are performed.")
    results = []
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
        results.append(evaluate(gin, sessions, title))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps({
        "checkpoint": str(CHECKPOINT),
        "evaluation": "fixed saved V5 GIN; no benchmark fitting",
        "limitations": [
            "Benign counterparts are project-authored fillers, not original InjecAgent benign sessions.",
            "InjecAgent tool names are mapped to TrustLock mock capabilities by project assumption.",
            "Cross-dataset results are diagnostic and do not establish production security performance.",
        ],
        "results": results,
    }, indent=2), encoding="utf-8")
    print("\\nSaved machine-readable metrics:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
