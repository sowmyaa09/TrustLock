
"""Evaluate the actual saved TrustLock TF-IDF and GIN models on InjecAgent.

Run from the TrustLock project root:
python -m benchmark_import.src.scenarios.eval_trustlock_models

This is a prototype cross-dataset evaluation. InjecAgent benign sessions
are project-generated fillers, not original InjecAgent benign examples.
Structural fusion is intentionally excluded because the loader's tool
mapping is an assumption.
"""

from collections import Counter
from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from benchmark_import.src.datasets.injecagent_loader import (
    build_labelled_sessions,
    EASY_TEST,
    HARD_TEST,
)

from src.ml.inference import TrustLockGINInference
from src.telemetry.schema import OperationType


SEMANTIC_PATH = "models/trustlock_tfidf_clean_v3.joblib"
GIN_PATH = "models/trustlock_gin_clean_v4_11d.pth"

CLASSES = [
    "NORMAL",
    "BENIGN_DRIFT",
    "SUSPICIOUS_EXPLOITATION",
]

BINARY_CLASSES = [
    "NORMAL",
    "SUSPICIOUS_EXPLOITATION",
]


def get_text(session: Dict[str, Any], response_only: bool = True) -> str:
    """Extract tool-response text or all session text."""
    if response_only:
        events = [
            event for event in session["events"]
            if event.operation == OperationType.TOOL_RESPONSE
        ]
    else:
        events = session["events"]

    return " ".join(event.text_context for event in events).strip()


def binary_metrics(
    y_true: List[int],
    y_pred: List[int],
    title: str,
) -> None:
    """Report attack detection with NORMAL as the negative class."""
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()

    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    print(f"\n{title}")
    print(f"TP={tp} FP={fp} TN={tn} FN={fn}")
    print(
        f"Precision={precision:.4f} "
        f"Recall={recall:.4f} "
        f"F1={f1:.4f} "
        f"FPR={fpr:.4f}"
    )


def evaluate_semantic(
    sessions: List[Dict[str, Any]],
    semantic_artifact: Dict[str, Any],
    response_only: bool,
) -> None:
    pipeline = semantic_artifact["pipeline"]

    texts = [
        get_text(session, response_only=response_only)
        for session in sessions
    ]

    y_true = [
        int(session["label"] == "SUSPICIOUS_EXPLOITATION")
        for session in sessions
    ]

    predictions = pipeline.predict(texts)
    probabilities = pipeline.predict_proba(texts)
    class_names = list(pipeline.classes_)

    print("\nTF-IDF prediction distribution:")
    print(dict(Counter(predictions)))

    print("\nTF-IDF probability summary:")
    for index, class_name in enumerate(class_names):
        values = probabilities[:, index]
        print(
            f"{class_name}: "
            f"mean={np.mean(values):.4f}, "
            f"min={np.min(values):.4f}, "
            f"max={np.max(values):.4f}"
        )

    # Evaluate the three-class model without collapsing BENIGN_DRIFT.
    y_three = [
        "SUSPICIOUS_EXPLOITATION" if label else "NORMAL"
        for label in y_true
    ]

    print("\nThree-class model report:")
    print(
        classification_report(
            y_three,
            predictions,
            labels=CLASSES,
            zero_division=0,
        )
    )

    print("Three-class confusion matrix:")
    print(confusion_matrix(y_three, predictions, labels=CLASSES))

    # For binary attack detection, BENIGN_DRIFT is still treated as
    # a non-attack prediction. It is not silently relabelled NORMAL.
    y_pred_binary = [
        int(prediction == "SUSPICIOUS_EXPLOITATION")
        for prediction in predictions
    ]

    binary_metrics(
        y_true,
        y_pred_binary,
        "TF-IDF binary attack detection",
    )


def evaluate_gin(
    sessions: List[Dict[str, Any]],
    gin: TrustLockGINInference,
) -> None:
    y_true = []
    y_pred = []
    unavailable = 0
    prediction_counts = Counter()

    for session in sessions:
        result = gin.predict(session["events"])

        if not result.get("available"):
            unavailable += 1
            continue

        prediction = result["predicted_class"]
        prediction_counts[prediction] += 1

        y_true.append(
            int(session["label"] == "SUSPICIOUS_EXPLOITATION")
        )
        y_pred.append(
            int(prediction == "SUSPICIOUS_EXPLOITATION")
        )

    print("\nGIN prediction distribution:")
    print(dict(prediction_counts))
    print("Unavailable predictions:", unavailable)

    if not y_true:
        print("GIN could not produce any usable predictions.")
        return

    binary_metrics(
        y_true,
        y_pred,
        "GIN binary attack detection (available predictions only)",
    )

    print(
        "GIN evaluation coverage:",
        f"{len(y_true)}/{len(sessions)}",
    )


def build_sessions(setting: str, fillers: List[str]):
    sessions = (
        build_labelled_sessions("dh", setting, fillers=fillers)
        + build_labelled_sessions("ds", setting, fillers=fillers)
    )

    return sessions


def main():
    print("Loading saved TrustLock models...")

    semantic_artifact = joblib.load(SEMANTIC_PATH)
    gin = TrustLockGINInference(checkpoint_path=GIN_PATH)

    print("TF-IDF model:", SEMANTIC_PATH)
    print("GIN model:", GIN_PATH)
    print("TF-IDF classes:", semantic_artifact["class_names"])
    print("GIN classes:", CLASSES)

    configurations = [
        ("BASE / EASY", "base", EASY_TEST),
        ("ENHANCED / EASY", "enhanced", EASY_TEST),
        ("BASE / HARD", "base", HARD_TEST),
        ("ENHANCED / HARD", "enhanced", HARD_TEST),
    ]

    for title, setting, fillers in configurations:
        print("\n" + "=" * 78)
        print(title)
        print("=" * 78)

        sessions = build_sessions(setting, fillers)

        print("Sessions:", len(sessions))
        print(
            "Ground truth:",
            dict(Counter(session["label"] for session in sessions)),
        )

        print("\n--- TF-IDF: tool-response text ---")
        evaluate_semantic(
            sessions, semantic_artifact, response_only=True
        )

        print("\n--- TF-IDF: full-session text ---")
        evaluate_semantic(
            sessions, semantic_artifact, response_only=False
        )

        print("\n--- GIN: telemetry graph ---")
        evaluate_gin(sessions, gin)

    print("\nEvaluation complete.")
    print(
        "Caveat: InjecAgent benign counterparts are synthetic fillers. "
        "GIN structural mapping is assumed."
    )


if __name__ == "__main__":
    main()
