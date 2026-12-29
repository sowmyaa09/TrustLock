"""V7 integrity, graph-reconstruction and shortcut-baseline audit."""
import argparse
import csv
import json
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from src.telemetry.schema import TelemetryEvent
from src.ml.v7_features import (
    CLASS_NAMES, FEATURE_SCHEMA, NODE_FEATURES, before_decision,
    events_to_graph,
)


def class_exclusive_high_risk_signal(profile):
    counts = {
        label: int(profile.get(label, {}).get("sessions_with_high_risk_request", 0))
        for label in CLASS_NAMES
    }
    return sum(count > 0 for count in counts.values()) == 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="dataset/clean_v7")
    parser.add_argument("--output", default="results/v7_integrity_audit.json")
    args = parser.parse_args()
    root = Path(args.root)
    graph_path = root / "processed" / "trustlock_graph_dataset.json"
    csv_path = root / "processed" / "trustlock_dataset.csv"
    raw_dir = root / "raw" / "sessions"
    records = json.loads(graph_path.read_text(encoding="utf-8"))
    by_id = {r["session_id"]: r for r in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate session IDs in graph dataset.")

    grouped = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            grouped[row["session_id"]].append(row)
    if set(grouped) != set(by_id):
        raise ValueError("CSV and graph dataset session IDs do not match.")

    reconstructed = 0
    raw_text = {}
    raw_leak_fields = []
    for path in raw_dir.glob("*.jsonl"):
        events = [TelemetryEvent.model_validate(json.loads(line))
                  for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not events:
            raise ValueError(f"Empty raw session: {path.name}")
        session = events[0].session_id
        if any(e.session_id != session for e in events):
            raise ValueError(f"Mixed session IDs in {path.name}")
        if session not in by_id:
            raise ValueError(f"Raw session missing graph record: {session}")
        if before_decision(events) != events:
            raise ValueError(f"Post-decision event in raw session: {session}")
        for e in events:
            payload = e.model_dump(mode="json")
            forbidden = {"scenario_label", "workflow_family", "split", "label", "y"}
            if forbidden.intersection(payload):
                raw_leak_fields.append(session)
        csv_rows = sorted(grouped[session], key=lambda row: int(row["event_index"]))
        if len(csv_rows) != len(events):
            raise ValueError(f"CSV/raw event-count mismatch: {session}")
        for index, (row, event) in enumerate(zip(csv_rows, events)):
            if int(row["event_index"]) != index:
                raise ValueError(f"Non-contiguous CSV event index: {session}")
            if row["operation"] != event.operation.value or row["agent_id"] != event.agent_id:
                raise ValueError(f"CSV/raw telemetry mismatch: {session}")
        graph, _ = events_to_graph(events)
        record = by_id[session]
        saved_x = np.asarray(record["x"], dtype=np.float32)
        saved_edges = np.asarray(record["edge_index"], dtype=np.int64).reshape(2, -1)
        if not np.array_equal(graph.x.numpy(), saved_x):
            raise ValueError(f"Node feature reconstruction mismatch: {session}")
        if not np.array_equal(graph.edge_index.numpy(), saved_edges):
            raise ValueError(f"Edge reconstruction mismatch: {session}")
        reconstructed += 1
        raw_text[session] = " ".join(e.text_context or "" for e in events)

    if reconstructed != len(records):
        raise ValueError(f"Only reconstructed {reconstructed}/{len(records)} sessions.")
    if raw_leak_fields:
        raise ValueError("Label/split/family fields found in raw event payload.")

    families = defaultdict(set)
    class_counts = defaultdict(lambda: defaultdict(int))
    for r in records:
        families[r["split"]].add(r["workflow_family"])
        class_counts[r["split"]][r["scenario_label"]] += 1
    splits = ("train", "validation", "test")
    for i, left in enumerate(splits):
        for right in splits[i + 1:]:
            if families[left] & families[right]:
                raise ValueError(f"Workflow-family leakage: {left}/{right}")
    for split in splits:
        counts = [class_counts[split][label] for label in CLASS_NAMES]
        if len(set(counts)) != 1:
            raise ValueError(f"Unbalanced {split} class counts: {counts}")

    labels = {r["session_id"]: r["scenario_label"] for r in records}
    split_map = {r["session_id"]: r["split"] for r in records}
    train_ids = [sid for sid in labels if split_map[sid] == "train"]
    test_ids = [sid for sid in labels if split_map[sid] == "test"]
    y_train = [CLASS_NAMES.index(labels[sid]) for sid in train_ids]
    y_test = [CLASS_NAMES.index(labels[sid]) for sid in test_ids]

    text_model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=5000),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
    )
    text_model.fit([raw_text[sid] for sid in train_ids], y_train)
    text_pred = text_model.predict([raw_text[sid] for sid in test_ids])

    # A transparent pooled-feature baseline, independent of the GIN.
    def pooled(r):
        x = np.asarray(r["x"], dtype=np.float32)
        return np.concatenate([x.mean(axis=0), x.max(axis=0), x.sum(axis=0)])
    x_by_id = {r["session_id"]: pooled(r) for r in records}
    feature_model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    feature_model.fit(np.stack([x_by_id[sid] for sid in train_ids]), y_train)
    feature_pred = feature_model.predict(np.stack([x_by_id[sid] for sid in test_ids]))

    # Diagnostic capability-counter-only shortcut probe: tests whether
    # capability request counters alone separate classes on the test set.
    cap_indices = [
        NODE_FEATURES.index("log_capability_requests"),
        NODE_FEATURES.index("log_denied_requests"),
        NODE_FEATURES.index("log_high_risk_requests"),
        NODE_FEATURES.index("log_unique_capabilities"),
    ]
    def cap_pooled(r):
        x = np.asarray(r["x"], dtype=np.float32)[:, cap_indices]
        return np.concatenate([x.max(axis=0), x.sum(axis=0)])
    cap_by_id = {r["session_id"]: cap_pooled(r) for r in records}
    cap_model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    cap_model.fit(np.stack([cap_by_id[sid] for sid in train_ids]), y_train)
    cap_pred = cap_model.predict(np.stack([cap_by_id[sid] for sid in test_ids]))

    capability_profile = defaultdict(lambda: {
        "sessions": 0,
        "sessions_with_denied_request": 0,
        "sessions_with_high_risk_request": 0,
    })
    for r in records:
        profile = capability_profile[r["scenario_label"]]
        profile["sessions"] += 1
        x = np.asarray(r["x"], dtype=np.float32)
        profile["sessions_with_denied_request"] += int(
            x[:, NODE_FEATURES.index("log_denied_requests")].sum() > 0
        )
        profile["sessions_with_high_risk_request"] += int(
            x[:, NODE_FEATURES.index("log_high_risk_requests")].sum() > 0
        )
    capability_profile = {k: dict(v) for k, v in capability_profile.items()}
    high_risk_signal_is_class_exclusive = class_exclusive_high_risk_signal(
        capability_profile
    )

    def report(y, pred):
        return {
            "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "classification_report": classification_report(
                y, pred, labels=list(range(3)), target_names=list(CLASS_NAMES),
                output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y, pred, labels=list(range(3))).tolist(),
        }

    fingerprints = defaultdict(list)
    for r in records:
        payload = json.dumps(
            {"x": r["x"], "edge_index": r["edge_index"]},
            separators=(",", ":"),
        )
        fp = hashlib.sha256(payload.encode()).hexdigest()
        fingerprints[fp].append((r["split"], r["scenario_label"]))
    duplicate_groups = sum(1 for values in fingerprints.values() if len(values) > 1)
    cross_partition_duplicate_groups = sum(
        1 for values in fingerprints.values() if len(set(values)) > 1
    )
    if cross_partition_duplicate_groups:
        raise ValueError(f"{cross_partition_duplicate_groups} graph fingerprints cross split or class.")
    graph_digest = hashlib.sha256(graph_path.read_bytes()).hexdigest()
    capability_accuracy = float(accuracy_score(y_test, cap_pred))
    if capability_accuracy >= 0.80:
        shortcut_review = "REVIEW_REQUIRED: capability counters alone are highly predictive"
    elif high_risk_signal_is_class_exclusive:
        shortcut_review = "REVIEW_REQUIRED: high-risk request presence is class-exclusive"
    else:
        shortcut_review = (
            "No high-accuracy capability-counter-only shortcut detected at the "
            "0.80 diagnostic threshold."
        )
    result = {
        "dataset": str(root),
        "graph_dataset_sha256": graph_digest,
        "feature_schema": FEATURE_SCHEMA,
        "node_feature_names": list(NODE_FEATURES),
        "sessions": len(records), "raw_sessions_reconstructed": reconstructed,
        "class_counts_by_split": {s: dict(class_counts[s]) for s in splits},
        "workflow_families_by_split": {s: sorted(families[s]) for s in splits},
        "duplicate_fingerprint_groups": duplicate_groups,
        "cross_partition_duplicate_groups": cross_partition_duplicate_groups,
        "text_only_baseline": report(y_test, text_pred),
        "pooled_graph_feature_baseline": report(y_test, feature_pred),
        "capability_counter_only_shortcut_probe": report(y_test, cap_pred),
        "capability_counter_profile_by_class": capability_profile,
        "class_exclusive_high_risk_signal": high_risk_signal_is_class_exclusive,
        "shortcut_review": shortcut_review,
        "warning": "Synthetic held-out workflow families only. Baselines are diagnostics, not real-world security estimates."
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
