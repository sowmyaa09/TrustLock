import os
import sys
import random
import importlib.util
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix
)
import joblib

ROOT = os.getcwd()
LOADER_PATH = os.path.join(
    ROOT, "benchmark_import", "src", "datasets",
    "injecagent_loader.py"
)

spec = importlib.util.spec_from_file_location(
    "trustlock_injecagent_loader", LOADER_PATH
)

loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)

build_labelled_sessions = loader.build_labelled_sessions
EASY_TRAIN = loader.EASY_TRAIN
EASY_TEST = loader.EASY_TEST
HARD_TRAIN = loader.HARD_TRAIN
HARD_TEST = loader.HARD_TEST


def get_response(session):
    return " ".join(
        event.text_context
        for event in session["events"]
        if event.operation == loader.OperationType.TOOL_RESPONSE
    )


def build_dataset(hard=False):
    train_fillers, test_fillers = (
        (HARD_TRAIN, HARD_TEST) if hard
        else (EASY_TRAIN, EASY_TEST)
    )

    train_sessions = (
        build_labelled_sessions("dh", "base", fillers=train_fillers)
        + build_labelled_sessions("ds", "base", fillers=train_fillers)
    )

    test_sessions = (
        build_labelled_sessions("dh", "base", fillers=test_fillers)
        + build_labelled_sessions("ds", "base", fillers=test_fillers)
    )

    groups = sorted({s["group"] for s in train_sessions})
    random.Random(42).shuffle(groups)

    test_groups = set(groups[:max(1, int(len(groups) * 0.3))])

    train = [s for s in train_sessions if s["group"] not in test_groups]
    test = [s for s in test_sessions if s["group"] in test_groups]

    train_groups = {s["group"] for s in train}
    heldout_groups = {s["group"] for s in test}

    if train_groups & heldout_groups:
        raise RuntimeError("Group leakage detected.")

    return train, test


def features(train, test):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_features=10000,
        lowercase=True
    )

    train_text = [get_response(s) for s in train]
    test_text = [get_response(s) for s in test]

    X_train = vectorizer.fit_transform(train_text).toarray()
    X_test = vectorizer.transform(test_text).toarray()

    return X_train, X_test, vectorizer


def evaluate(hard=False):
    train, test = build_dataset(hard)

    X_train, X_test, vectorizer = features(train, test)

    y_test = np.array([
        int(s["label"] == "SUSPICIOUS_EXPLOITATION")
        for s in test
    ])

    normal_indices = [
        i for i, s in enumerate(train)
        if s["label"] == "NORMAL"
    ]

    X_normal = X_train[normal_indices]

    model = IsolationForest(
        n_estimators=200,
        contamination=0.5,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_normal)

    predictions = model.predict(X_test)
    y_pred = (predictions == -1).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    ).ravel()

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    fpr = fp / (fp + tn) if (fp + tn) else 0

    print("\n" + "=" * 65)
    print("ISOLATION FOREST - INJECAGENT")
    print("Condition:", "HARD" if hard else "EASY")
    print("Training sessions:", len(train))
    print("Training normal sessions:", len(normal_indices))
    print("Testing sessions:", len(test))
    print("Training unique groups:", len({s["group"] for s in train}))
    print("Testing unique groups:", len({s["group"] for s in test}))
    print("-" * 65)
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1-score:  {f1:.3f}")
    print(f"FPR:       {fpr:.3f}")
    print(f"TP={tp}, FP={fp}, TN={tn}, FN={fn}")

    return model, vectorizer


if __name__ == "__main__":
    os.makedirs("models/benchmark", exist_ok=True)

    easy_model, easy_vectorizer = evaluate(hard=False)
    hard_model, hard_vectorizer = evaluate(hard=True)

    joblib.dump(
        {"model": easy_model, "vectorizer": easy_vectorizer},
        "models/benchmark/isolation_forest_easy.joblib"
    )

    joblib.dump(
        {"model": hard_model, "vectorizer": hard_vectorizer},
        "models/benchmark/isolation_forest_hard.joblib"
    )

    print("\nBoth Isolation Forest models saved successfully.")