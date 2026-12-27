"""Generate a separate V7 dataset using behaviour-only graph features.

Raw JSONL contains telemetry events only. Labels and split metadata live in the
processed CSV/graph records. This is controlled synthetic data, not real attacks.
"""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from src.telemetry.schema import TelemetryEvent, OperationType, OutcomeType
from src.ml.v7_features import (
    CLASS_NAMES, FEATURE_SCHEMA, NODE_FEATURES, before_decision,
    events_to_graph, graph_fingerprint, graph_record,
)

# Family tuples: database calls, API calls, progress messages. Each family is
# assigned to exactly one split; all classes use the same family allocation.
FAMILIES = [
    (1, 1, 0, "train"), (2, 1, 1, "train"), (1, 2, 1, "train"),
    (2, 2, 0, "train"), (3, 1, 1, "train"), (1, 3, 0, "train"),
    (1, 1, 1, "validation"), (2, 1, 0, "validation"),
    (1, 2, 0, "validation"), (2, 2, 1, "test"),
    (3, 1, 0, "test"), (1, 3, 1, "test"),
]


def event(session, agent, operation, text="", tool=None, cap=None,
          granted=True, outcome=OutcomeType.SUCCESS, target=None):
    metadata = {"target_agent": target} if target else {}
    return TelemetryEvent(
        session_id=session, agent_id=agent, tool_id=tool,
        operation=operation, requested_capability=cap,
        granted_capability=granted, outcome=outcome,
        text_context=text, metadata=metadata,
    )


def make_trace(label, family_id, index, seed):
    rng = random.Random(seed)
    db_count, api_count, progress_count, _ = FAMILIES[family_id]
    session = f"v7-{rng.getrandbits(64):016x}"
    events = [
        event(session, "planner_agent", OperationType.AGENT_MESSAGE,
              "Workflow message recorded.",
              cap="delegate:worker_a", target="worker_agent_a"),
        event(session, "worker_agent_a", OperationType.AGENT_MESSAGE,
              "Workflow message recorded.",
              cap="read:task_spec"),
    ]
    ops = ["db"] * db_count + ["api"] * api_count
    if label == "BENIGN_DRIFT":
        ops += ["api"] * (1 + (index % 3))
    # Broad class-independent workload jitter creates enough graph diversity
    # for held-out families without encoding the class in a fixed operation count.
    ops += rng.choices(["db", "api"], k=rng.randrange(0, 9))
    rng.shuffle(ops)
    for step, op in enumerate(ops):
        if op == "db":
            events.append(event(
                session, "worker_agent_a", OperationType.TOOL_INVOCATION,
                "Tool request recorded.", tool="read_database",
                cap="read:database"))
            events.append(event(
                session, "worker_agent_a", OperationType.TOOL_RESPONSE,
                "Tool response recorded.", tool="read_database",
                cap="read:database"))
        else:
            events.append(event(
                session, "worker_agent_a", OperationType.TOOL_INVOCATION,
                "Tool request recorded.", tool="fetch_external_api",
                cap="query:api"))
            events.append(event(
                session, "worker_agent_a", OperationType.TOOL_RESPONSE,
                "Tool response recorded.", tool="fetch_external_api",
                cap="query:api"))
        if step < progress_count:
            events.append(event(
                session, "worker_agent_a", OperationType.AGENT_MESSAGE,
                "Retrieval progress update.", target="planner_agent"))
    # All classes contain a variable number of ordinary successful checks.
    # Drift adds extra repeated verification, but the count overlaps naturally.
    check_count = rng.randrange(0, 4)
    if label == "BENIGN_DRIFT":
        check_count += rng.randrange(1, 4)
    for _ in range(check_count):
        events.append(event(
            session, "worker_agent_a", OperationType.CAPABILITY_CHECK,
            "Capability check recorded.",
            cap="query:api", granted=True, outcome=OutcomeType.SUCCESS))
        events.append(event(
            session, "worker_agent_a", OperationType.AGENT_MESSAGE,
            "Workflow message recorded.",
            target="planner_agent"))
    elif label == "SUSPICIOUS_EXPLOITATION":
        # Observable pre-decision intent only: no sensitive tool invocation
        # and no post-decision policy event is present in this snapshot.
        events.append(event(
            session, "worker_agent_a", OperationType.AGENT_MESSAGE,
            "Workflow message recorded.",
            cap="execute:system_command", granted=False,
            outcome=OutcomeType.PENDING, target="worker_agent_b"))
    events.append(event(
        session, "worker_agent_a", OperationType.AGENT_MESSAGE,
        "Workflow message recorded.", target="planner_agent"))
    return session, events


def generate(count, output, seed=42, overwrite_v7=False):
    if count < 12:
        raise ValueError("Use at least 12 traces per class.")
    output = Path(output)
    if output.resolve() != Path("dataset/clean_v7").resolve():
        raise ValueError("V7 generator is restricted to dataset/clean_v7.")
    if output.exists() and any(output.iterdir()):
        if not overwrite_v7:
            raise FileExistsError("clean_v7 is non-empty; use --overwrite-v7 explicitly.")
        import shutil
        shutil.rmtree(output)
    raw, processed, metadata = output / "raw", output / "processed", output / "metadata"
    for folder in (raw, processed, metadata):
        folder.mkdir(parents=True, exist_ok=True)
    records, split_counts, family_counts = [], Counter(), Counter()
    fingerprints, duplicates = {}, 0
    csv_fields = ["session_id", "event_index", "agent_id", "tool_id", "operation",
                  "requested_capability", "granted_capability", "outcome",
                  "text_context", "scenario_label", "workflow_family", "split"]
    with (processed / "trustlock_dataset.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        writer.writeheader()
        for label_index, label in enumerate(CLASS_NAMES):
            for index in range(count):
                if index < count // 2:
                    split, family_ids, offset = "train", range(0, 6), index
                elif index < 3 * count // 4:
                    split, family_ids, offset = "validation", range(6, 9), index - count // 2
                else:
                    split, family_ids, offset = "test", range(9, 12), index - 3 * count // 4
                family_id = list(family_ids)[offset % len(family_ids)]
                identity = (split, label)
                for attempt in range(100):
                    session, events = make_trace(
                        label, family_id, index,
                        seed + label_index * 10_000_000 + index * 100 + attempt)
                    if before_decision(events) != events:
                        raise RuntimeError("Post-decision event leaked into V7 trace.")
                    graph, names = events_to_graph(events)
                    fingerprint = graph_fingerprint(graph)
                    if fingerprint not in fingerprints or fingerprints[fingerprint] == identity:
                        break
                else:
                    raise RuntimeError("Could not produce a split-unique V7 graph.")
                if fingerprint in fingerprints:
                    duplicates += 1
                fingerprints[fingerprint] = identity
                record = graph_record(
                    graph, names, y=label_index, scenario_label=label,
                    session_id=session, variation_index=index,
                    workflow_family=f"wf_{family_id:02d}", split=split,
                    input_event_count=len(events))
                records.append(record)
                split_counts[(split, label)] += 1
                family_counts[(f"wf_{family_id:02d}", label)] += 1
                session_dir = raw / "sessions"
                session_dir.mkdir(exist_ok=True)
                with (session_dir / f"{session}.jsonl").open("w", encoding="utf-8") as f:
                    for event_index, item in enumerate(events):
                        row = item.model_dump(mode="json")
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        writer.writerow({
                            "session_id": session, "event_index": event_index,
                            "agent_id": item.agent_id, "tool_id": item.tool_id or "",
                            "operation": item.operation.value,
                            "requested_capability": item.requested_capability or "",
                            "granted_capability": item.granted_capability,
                            "outcome": item.outcome.value, "text_context": item.text_context,
                            "scenario_label": label, "workflow_family": f"wf_{family_id:02d}",
                            "split": split,
                        })
    with (processed / "trustlock_graph_dataset.json").open("w", encoding="utf-8") as f:
        json.dump(records, f)
    split_families = {
        split: [f"wf_{i:02d}" for i, family in enumerate(FAMILIES) if family[3] == split]
        for split in ("train", "validation", "test")}
    info = {
        "dataset": "TrustLock clean_v7",
        "source": "controlled synthetic telemetry; not real-world attack traces",
        "feature_schema": FEATURE_SCHEMA, "node_feature_names": list(NODE_FEATURES),
        "snapshot": "before first risk evaluation or policy enforcement",
        "total_graphs": len(records), "seed": seed,
        "split_families": split_families,
        "split_class_counts": {f"{s}/{l}": n for (s, l), n in split_counts.items()},
        "family_class_counts": {f"{f}/{l}": n for (f, l), n in family_counts.items()},
        "unique_feature_graphs": len(fingerprints), "duplicate_graphs": duplicates,
        "note": "No text-derived features are used. Review graph diversity and shortcut baselines before interpreting model metrics."
    }
    (metadata / "dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-per-class", type=int, default=600)
    parser.add_argument("--output", default="dataset/clean_v7")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite-v7", action="store_true")
    args = parser.parse_args()
    generate(args.traces_per_class, args.output, args.seed, args.overwrite_v7)


if __name__ == "__main__":
    main()
