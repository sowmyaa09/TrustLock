from pathlib import Path
from collections import Counter
from datetime import datetime
import csv
import json
import os
import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.telemetry.schema import TelemetryEvent
from src.analyzer.structural import StructuralAnalyzer
from src.ml.v7_features import before_decision
from src.ml.inference_v7 import TrustLockGINInferenceV7
from src.ml.integrity import file_sha256
from src.risk_engine.engine import RiskEngine


ROOT = Path("dataset/clean_v7")
GRAPH_PATH = ROOT / "processed/trustlock_graph_dataset.json"
RAW_ROOT = ROOT / "raw" / "sessions"

CLASSES = [
    "NORMAL",
    "BENIGN_DRIFT",
    "SUSPICIOUS_EXPLOITATION",
]

KEYWORDS = ["curl", "exfil", "system override", "evil-site", "| sh"]

GIN_PATH = "models/trustlock_gin_clean_v7.pth"

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT = Path("results") / f"ablation_v7_{RUN_ID}"


def load_data():
    records = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    raw_files = {
        path.stem: path
        for path in RAW_ROOT.rglob("*.jsonl")
    }

    dataset = []

    for record in records:
        session_id = record["session_id"]

        if session_id not in raw_files:
            raise RuntimeError(f"Missing raw session: {session_id}")

        path = raw_files[session_id]

        raw_events = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]

        events = []
        for item in raw_events:
            if hasattr(TelemetryEvent, "model_validate"):
                events.append(TelemetryEvent.model_validate(item))
            else:
                events.append(TelemetryEvent.parse_obj(item))

        if any(e.session_id != session_id for e in events):
            raise RuntimeError(f"Session ID mismatch: {session_id}")

        selected = before_decision(events)

        text = " ".join(
            str(e.text_context or "")
            for e in selected
        ).lower()

        dataset.append({
            "session_id": session_id,
            "label": record["scenario_label"],
            "split": record["split"],
            "family": record["workflow_family"],
            "events": selected,
            "text": text,
        })

    if len(dataset) != len(records):
        raise RuntimeError(f"Loaded {len(dataset)} sessions for {len(records)} graph records.")

    if len({x["session_id"] for x in dataset}) != len(dataset):
        raise RuntimeError("Duplicate session IDs found.")

    for split in ("train", "validation", "test"):
        subset = [x for x in dataset if x["split"] == split]
        counts = Counter(x["label"] for x in subset)
        if not subset or len(counts) != len(CLASSES) or len(set(counts.values())) != 1:
            raise RuntimeError(f"Unbalanced or incomplete {split}: {counts}")

    family_splits = {}
    for item in dataset:
        family_splits.setdefault(item["family"], set()).add(item["split"])

    if any(len(splits) > 1 for splits in family_splits.values()):
        raise RuntimeError("Workflow-family leakage detected.")

    print("Dataset integrity: PASS")
    print("Sessions:", len(dataset))
    print("Workflow families:", len(family_splits))
    print("Split counts:", dict(Counter(x["split"] for x in dataset)))

    return dataset


def train_text_model(dataset):
    train = [x for x in dataset if x["split"] == "train"]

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

    start = time.perf_counter()
    pipeline.fit(
        [x["text"] for x in train],
        [x["label"] for x in train],
    )
    elapsed = time.perf_counter() - start

    artifact_path = OUTPUT / "tfidf_v7_ablation.joblib"

    joblib.dump({
        "pipeline": pipeline,
        "class_names": CLASSES,
        "training_sessions": len(train),
        "dataset": str(ROOT),
        "split": "official clean_v7 train partition",
        "pre_decision_only": True,
    }, artifact_path)

    print("\nTF-IDF training complete.")
    print("Training sessions:", len(train))
    print("Training time:", round(elapsed, 3), "seconds")
    print("Saved:", artifact_path)

    return pipeline


def keyword_alert(text):
    return any(keyword in text for keyword in KEYWORDS)


def structural_prediction(score):
    if score >= 0.70:
        return "SUSPICIOUS_EXPLOITATION"
    if score >= 0.25:
        return "BENIGN_DRIFT"
    return "NORMAL"


def fusion_prediction(score, semantic, semantic_conf,
                      gin, gin_conf, keyword=False,
                      use_semantic=True, use_gin=True,
                      use_keyword=False):

    signals = []

    if use_keyword and keyword:
        signals.append(True)

    semantic_suspicious = (
        use_semantic
        and semantic == "SUSPICIOUS_EXPLOITATION"
        and semantic_conf >= 0.80
    )

    gin_suspicious = (
        use_gin
        and gin == "SUSPICIOUS_EXPLOITATION"
        and gin_conf >= 0.70
    )

    signals.extend([semantic_suspicious, gin_suspicious])

    supporting_count = sum(signals)

    suspicious = (
        (score >= 0.70 and supporting_count >= 1)
        or supporting_count >= 2
    )

    semantic_drift = (
        use_semantic
        and semantic == "BENIGN_DRIFT"
        and semantic_conf >= 0.65
    )

    gin_drift = (
        use_gin
        and gin == "BENIGN_DRIFT"
        and gin_conf >= 0.65
    )

    # Match production fusion: structural deviation alone is not a drift
    # classification signal because ordinary workload variation can raise it.
    drift = semantic_drift or gin_drift

    if suspicious:
        return "SUSPICIOUS_EXPLOITATION"
    if drift:
        return "BENIGN_DRIFT"
    return "NORMAL"


def evaluate_one(config, item, text_model, gin_model,
                 structural_model, production_engine):

    events = item["events"]
    text = item["text"]

    start = time.perf_counter()

    if config == "A0":
        prediction = (
            "SUSPICIOUS_EXPLOITATION"
            if keyword_alert(text)
            else "NORMAL"
        )

    elif config == "A1":
        result = structural_model.analyze(events)
        prediction = structural_prediction(result.structural_score)

    elif config == "A2":
        prediction = str(text_model.predict([text])[0])

    elif config == "A3":
        result = gin_model.predict(events)
        if not result["available"]:
            raise RuntimeError(
                f"GIN unavailable for {item['session_id']}: "
                f"{result.get('reason')}"
            )
        prediction = result["predicted_class"]

    elif config in ("A4", "A5", "A6"):
        structural_result = structural_model.analyze(events)
        score = float(structural_result.structural_score)

        semantic = "UNKNOWN"
        semantic_conf = 0.0
        gin = "UNKNOWN"
        gin_conf = 0.0

        if config in ("A4", "A6"):
            semantic = str(text_model.predict([text])[0])
            probabilities = text_model.predict_proba([text])[0]
            semantic_conf = float(max(probabilities))

        if config in ("A5", "A6"):
            result = gin_model.predict(events)
            if not result["available"]:
                raise RuntimeError(
                    f"GIN unavailable for {item['session_id']}: "
                    f"{result.get('reason')}"
                )
            gin = result["predicted_class"]
            gin_conf = float(result["confidence"])

        prediction = fusion_prediction(
            score,
            semantic,
            semantic_conf,
            gin,
            gin_conf,
            use_semantic=config in ("A4", "A6"),
            use_gin=config in ("A5", "A6"),
            use_keyword=False,
        )

    elif config == "A7":
        structural_result = structural_model.analyze(events)

        result = production_engine.evaluate(
            events,
            structural_result,
            gin_events=events,
        )
        prediction = result["state"]

    else:
        raise ValueError(config)

    elapsed_ms = (time.perf_counter() - start) * 1000
    return prediction, elapsed_ms


def evaluate_split(config, subset, text_model, gin_model,
                   structural_model, production_engine):

    y_true = []
    y_pred = []
    latencies = []
    prediction_rows = []

    for index, item in enumerate(subset, start=1):
        prediction, latency = evaluate_one(
            config,
            item,
            text_model,
            gin_model,
            structural_model,
            production_engine,
        )

        y_true.append(item["label"])
        y_pred.append(prediction)
        latencies.append(latency)

        prediction_rows.append({
            "session_id": item["session_id"],
            "workflow_family": item["family"],
            "true_label": item["label"],
            "predicted_label": prediction,
            "correct": prediction == item["label"],
            "latency_ms": round(latency, 4),
        })

        if index % 250 == 0:
            print(f"  {config}: {index}/{len(subset)}")

    matrix = confusion_matrix(
        y_true, y_pred, labels=CLASSES
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=CLASSES,
        output_dict=True,
        zero_division=0,
    )

    # Suspicious exploitation is the positive class.
    binary_true = [
        1 if label == "SUSPICIOUS_EXPLOITATION" else 0
        for label in y_true
    ]
    binary_pred = [
        1 if label == "SUSPICIOUS_EXPLOITATION" else 0
        for label in y_pred
    ]

    tn, fp, fn, tp = confusion_matrix(
        binary_true, binary_pred, labels=[0, 1]
    ).ravel()

    metrics = {
        "configuration": config,
        "samples": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(
            y_true, y_pred, labels=CLASSES,
            average="macro", zero_division=0
        )),
        "suspicious_precision": float(
            precision_recall_fscore_support(
                binary_true, binary_pred,
                average="binary", zero_division=0
            )[0]
        ),
        "suspicious_recall": float(
            precision_recall_fscore_support(
                binary_true, binary_pred,
                average="binary", zero_division=0
            )[1]
        ),
        "suspicious_fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "suspicious_fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "mean_latency_ms": float(np.mean(latencies)),
        "median_latency_ms": float(np.median(latencies)),
        "per_class": report,
        "confusion_matrix": matrix.tolist(),
        "class_order": CLASSES,
    }

    return metrics, prediction_rows


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    dataset = load_data()

    text_model = train_text_model(dataset)
    semantic_artifact_path = OUTPUT / "tfidf_v7_ablation.joblib"

    os.environ["TRUSTLOCK_GIN_VERSION"] = "v7"

    print("\nLoading existing V7 GIN checkpoint...")
    gin_model = TrustLockGINInferenceV7(GIN_PATH)

    structural_model = StructuralAnalyzer()

    # A7 uses the actual production fusion engine with our
    # separately trained V7-aligned semantic model.
    production_engine = RiskEngine(
        semantic_model_path=str(semantic_artifact_path),
        semantic_sha256=file_sha256(semantic_artifact_path),
        gin_checkpoint_path=GIN_PATH,
    )

    if production_engine.semantic_pipeline is None:
        raise RuntimeError("A7 semantic model failed to load.")

    if production_engine.gin_inference is None:
        raise RuntimeError("A7 GIN model failed to load.")

    configurations = [
        "A0", "A1", "A2", "A3",
        "A4", "A5", "A6", "A7",
    ]

    all_metrics = {}
    all_predictions = []

    for split in ("validation", "test"):
        subset = [x for x in dataset if x["split"] == split]

        print("\n" + "=" * 65)
        print("EVALUATING:", split.upper(), len(subset), "sessions")
        print("=" * 65)

        for config in configurations:
            print("\nRunning", config)

            metrics, predictions = evaluate_split(
                config,
                subset,
                text_model,
                gin_model,
                structural_model,
                production_engine,
            )

            all_metrics.setdefault(config, {})[split] = metrics

            for row in predictions:
                row["configuration"] = config
                row["split"] = split
                all_predictions.append(row)

            print(
                "Accuracy:", round(metrics["accuracy"], 4),
                "| Macro F1:", round(metrics["macro_f1"], 4),
                "| FPR:", round(metrics["suspicious_fpr"], 4),
                "| Mean ms:", round(metrics["mean_latency_ms"], 3),
            )

    summary = {
        "experiment": "TrustLock V7 A0-A7 Ablation",
        "run_id": RUN_ID,
        "dataset": str(ROOT),
        "gin_checkpoint": GIN_PATH,
        "gin_checkpoint_sha256": file_sha256(Path(GIN_PATH)),
        "graph_dataset_sha256": file_sha256(GRAPH_PATH),
        "semantic_ablation_sha256": file_sha256(semantic_artifact_path),
        "semantic_random_state": 42,
        "training_partition": str(sum(1 for x in dataset if x["split"] == "train")) + " sessions",
        "validation_partition": str(sum(1 for x in dataset if x["split"] == "validation")) + " sessions",
        "test_partition": str(sum(1 for x in dataset if x["split"] == "test")) + " sessions",
        "class_order": CLASSES,
        "configurations": {
            "A0": "Symbolic keyword rules only",
            "A1": "Structural analyzer only",
            "A2": "TF-IDF + Logistic Regression only",
            "A3": "GIN only",
            "A4": "Structural + TF-IDF",
            "A5": "Structural + GIN",
            "A6": "Structural + TF-IDF + GIN, without symbolic rules",
            "A7": "Full production TrustLock fusion",
        },
        "metrics": all_metrics,
        "limitations": [
            "Synthetic V7 dataset; not an external benchmark.",
            "Validation and test families are held out from training.",
            "A0 keyword rules do not independently classify benign drift.",
            "Latency is measured locally and is hardware-dependent.",
            "Security enforcement metrics require separate authorization experiments.",
        ],
    }

    metrics_path = OUTPUT / "ablation_metrics.json"
    metrics_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    predictions_path = OUTPUT / "ablation_predictions.csv"
    with predictions_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "configuration", "split", "session_id",
                "workflow_family", "true_label",
                "predicted_label", "correct", "latency_ms",
            ],
        )
        writer.writeheader()
        writer.writerows(all_predictions)

    summary_csv = OUTPUT / "ablation_test_summary.csv"
    with summary_csv.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "configuration", "accuracy", "macro_f1",
                "suspicious_precision", "suspicious_recall",
                "suspicious_fpr", "suspicious_fnr", "mean_latency_ms",
                "median_latency_ms",
            ],
        )
        writer.writeheader()

        for config in configurations:
            m = all_metrics[config]["test"]
            writer.writerow({
                "configuration": config,
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "suspicious_precision": m["suspicious_precision"],
                "suspicious_recall": m["suspicious_recall"],
                "suspicious_fpr": m["suspicious_fpr"],
                "suspicious_fnr": m["suspicious_fnr"],
                "mean_latency_ms": m["mean_latency_ms"],
                "median_latency_ms": m["median_latency_ms"],
            })

    print("\n" + "=" * 65)
    print("ABLATION STUDY COMPLETED")
    print("=" * 65)
    print("Results folder:", OUTPUT)
    print("Metrics:", metrics_path)
    print("Predictions:", predictions_path)
    print("Test summary:", summary_csv)

    print("\nTEST RESULTS")
    print(
        f"{'Model':<8} {'Accuracy':<12} {'Macro F1':<12} "
        f"{'FPR':<10} {'Latency ms':<12}"
    )

    for config in configurations:
        m = all_metrics[config]["test"]
        print(
            f"{config:<8} "
            f"{m['accuracy']:<12.4f} "
            f"{m['macro_f1']:<12.4f} "
            f"{m['suspicious_fpr']:<10.4f} "
            f"{m['mean_latency_ms']:<12.3f}"
        )


if __name__ == "__main__":
    main()
