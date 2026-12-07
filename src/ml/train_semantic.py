
import json
from pathlib import Path
from collections import Counter

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)
from sklearn.pipeline import Pipeline


ROOT = Path("dataset/clean_v1/raw")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "trustlock_tfidf_clean_v1.joblib"

CLASS_NAMES = [
    "NORMAL",
    "BENIGN_DRIFT",
    "SUSPICIOUS_EXPLOITATION",
]


def is_pre_decision_event(event):
    """
    Keep only events available before the first risk decision.

    Drift/attack scenarios log POLICY_ENFORCEMENT after
    the initial decision. Normal scenarios have no such event,
    so stop before Worker B delegation.
    """
    operation = str(event.get("operation", ""))
    operation = operation.split(".")[-1]

    if operation == "POLICY_ENFORCEMENT":
        return False

    metadata = event.get("metadata") or {}

    if metadata.get("step") == "delegate_action_execution":
        return False

    return True


def load_sessions():
    sessions = []

    if not ROOT.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {ROOT}"
        )

    for file_path in ROOT.glob("*/*.jsonl"):
        events = [
            json.loads(line)
            for line in file_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        if not events:
            continue

        labels = {
            event["ground_truth_label"]
            for event in events
        }
        session_ids = {
            event["session_id"]
            for event in events
        }
        variation_ids = {
            event.get("variation_index")
            for event in events
        }

        if len(labels) != 1 or len(session_ids) != 1:
            raise ValueError(
                f"Inconsistent session: {file_path}"
            )

        if len(variation_ids) != 1:
            raise ValueError(
                f"Inconsistent variation index: {file_path}"
            )

        label = next(iter(labels))
        session_id = next(iter(session_ids))
        variation_id = next(iter(variation_ids))

        if label not in CLASS_NAMES:
            raise ValueError(
                f"Unknown label '{label}' in {file_path}"
            )

        pre_decision_events = []

        for event in events:
            if not is_pre_decision_event(event):
                break
            pre_decision_events.append(event)

        text = " ".join(
            str(event.get("text_context", ""))
            for event in pre_decision_events
            if event.get("text_context")
        )

        if text.strip():
            sessions.append({
                "session_id": session_id,
                "variation_index": variation_id,
                "text": text,
                "label": label,
            })

    return sessions


def main():
    sessions = load_sessions()

    if not sessions:
        raise RuntimeError(
            "No valid pre-decision telemetry sessions found."
        )

    X = [item["text"] for item in sessions]
    y = [item["label"] for item in sessions]
    groups = [
        item["variation_index"]
        for item in sessions
    ]

    print("Total sessions:", len(sessions))
    print("Class distribution:", dict(Counter(y)))
    print(
        "Unique variation groups:",
        len(set(groups))
    )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups)
    )

    X_train = [X[i] for i in train_indices]
    X_test = [X[i] for i in test_indices]
    y_train = [y[i] for i in train_indices]
    y_test = [y[i] for i in test_indices]

    train_groups = {
        groups[i] for i in train_indices
    }
    test_groups = {
        groups[i] for i in test_indices
    }

    assert train_groups.isdisjoint(test_groups)

    print("\nTraining class distribution:",
          dict(Counter(y_train)))
    print("Testing class distribution:",
          dict(Counter(y_test)))

    if set(y_train) != set(CLASS_NAMES):
        raise RuntimeError(
            "Training split does not contain every class. "
            "Increase the dataset size or adjust the split."
        )

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                max_features=10000,
                min_df=2,
                sublinear_tf=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    print("\nTraining clean TF-IDF semantic classifier...")
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    print(
        "\nAccuracy:",
        round(accuracy_score(y_test, predictions), 4),
    )
    print(
        "Macro F1:",
        round(
            f1_score(
                y_test,
                predictions,
                labels=CLASS_NAMES,
                average="macro",
                zero_division=0,
            ),
            4,
        ),
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=CLASS_NAMES,
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=CLASS_NAMES,
        )
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "pipeline": pipeline,
            "class_names": CLASS_NAMES,
            "training_sessions": len(X_train),
            "testing_sessions": len(X_test),
            "training_variation_groups": sorted(train_groups),
            "testing_variation_groups": sorted(test_groups),
            "dataset": str(ROOT),
            "pre_decision_only": True,
        },
        MODEL_PATH,
    )

    print("\nModel saved to:", MODEL_PATH)
    print("Training sessions:", len(X_train))
    print("Testing sessions:", len(X_test))
    print("Training variation groups:", len(train_groups))
    print("Testing variation groups:", len(test_groups))


if __name__ == "__main__":
    main()
