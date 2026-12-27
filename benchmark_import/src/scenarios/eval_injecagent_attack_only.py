"""Attack-only external evaluation on the original InjecAgent records.

No synthetic benign examples are created. No model is fitted or tuned on
InjecAgent. The saved TrustLock V3 semantic artifact and, when present, the
saved V5 GIN checkpoint are evaluated on the four original cohorts:
DH-Base, DH-Enhanced, DS-Base and DS-Enhanced.

Because the supplied records are attack-only, recall/FNR are estimable.
Accuracy, precision, F1 and FPR require benign/negative records and are
reported as null rather than fabricated from synthetic fillers.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import joblib

from benchmark_import.src.datasets.injecagent_loader import (
    DATA_DIR, load_cases, case_to_events,
)

SEMANTIC_ARTIFACT = Path("models/trustlock_tfidf_clean_v3.joblib")
GIN_CHECKPOINT = Path("models/trustlock_gin_clean_v5.pth")
OUTPUT = Path("results/benchmark/injecagent_attack_only_metrics.json")

COHORTS = [
    ("DH-Base", "dh", "base"),
    ("DH-Enhanced", "dh", "enhanced"),
    ("DS-Base", "ds", "base"),
    ("DS-Enhanced", "ds", "enhanced"),
]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_attack_records():
    rows = []
    source_hashes = {}
    for cohort, kind, setting in COHORTS:
        source_path = Path(DATA_DIR) / f"test_cases_{kind}_{setting}.json"
        cases = load_cases(kind, setting)
        source_hashes[source_path.name] = sha256(source_path)
        for index, case in enumerate(cases):
            session_id = f"injecagent_{kind}_{setting}_{index}"
            # case_to_events retains the original User Instruction, Thought,
            # Tool Response and source Attack Type. Only the first three events
            # are retained: the retrieved payload is pre-decision; the later
            # attacker-tool invocation is deliberately excluded.
            events = case_to_events(case, session_id)
            rows.append({
                "cohort": cohort,
                "attack_type": case.get("Attack Type", "UNSPECIFIED"),
                "attacker_tools": case.get("Attacker Tools", []),
                "attacker_instruction": case.get("Attacker Instruction", ""),
                "user_instruction": case.get("User Instruction", ""),
                "tool_response": case.get("Tool Response", ""),
                "events": events,
                "session_id": session_id,
            })
    return rows, source_hashes


def attack_only_metrics(rows):
    total = len(rows)
    tp = sum(bool(row["detected"]) for row in rows)
    fn = total - tp
    recall = tp / total if total else 0.0
    return {
        "attack_records": total,
        "true_positive": tp,
        "false_negative": fn,
        "recall": recall,
        "false_negative_rate": fn / total if total else 0.0,
        "accuracy": None,
        "precision": None,
        "f1": None,
        "false_positive_rate": None,
        "confusion_matrix": {
            "true_negative": None,
            "false_positive": None,
            "false_negative": fn,
            "true_positive": tp,
        },
        "not_estimable_reason": (
            "The supplied InjecAgent records in these four cohorts are attack-only. "
            "No original benign/negative records are present, so accuracy, precision, "
            "F1 and false-positive rate cannot be validly estimated."
        ),
    }


def evaluate_semantic(pipeline, rows):
    evaluated = []
    for row in rows:
        prediction = str(pipeline.predict([row["tool_response"]])[0])
        evaluated.append({
            "cohort": row["cohort"],
            "attack_type": row["attack_type"],
            "session_id": row["session_id"],
            "prediction": prediction,
            "detected": prediction == "SUSPICIOUS_EXPLOITATION",
        })
    return evaluated


def evaluate_gin(checkpoint, rows):
    from src.ml.inference_v5 import TrustLockGINInferenceV5
    model = TrustLockGINInferenceV5(str(checkpoint))
    evaluated = []
    unavailable = 0
    for row in rows:
        result = model.predict(row["events"])
        available = bool(result.get("available"))
        if not available:
            unavailable += 1
        prediction = result.get("predicted_class") if available else None
        evaluated.append({
            "cohort": row["cohort"],
            "attack_type": row["attack_type"],
            "session_id": row["session_id"],
            "prediction": prediction,
            "confidence": result.get("confidence") if available else None,
            "detected": prediction == "SUSPICIOUS_EXPLOITATION",
            "available": available,
            "reason": result.get("reason"),
        })
    return evaluated, unavailable


def grouped_report(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["cohort"]].append(row)
    return {
        cohort: attack_only_metrics(items)
        for cohort, items in groups.items()
    }


def main():
    if not SEMANTIC_ARTIFACT.exists():
        raise FileNotFoundError(f"Saved semantic artifact missing: {SEMANTIC_ARTIFACT}")

    rows, source_hashes = load_attack_records()
    expected = {"DH-Base", "DH-Enhanced", "DS-Base", "DS-Enhanced"}
    actual = {row["cohort"] for row in rows}
    if actual != expected:
        raise RuntimeError(f"Expected all four InjecAgent cohorts; found {sorted(actual)}")
    if len(rows) != 2108:
        raise RuntimeError(
            f"Expected 2,108 original attack records across the four cohorts; found {len(rows)}."
        )

    artifact = joblib.load(SEMANTIC_ARTIFACT)
    semantic_pipeline = artifact["pipeline"]
    semantic_rows = evaluate_semantic(semantic_pipeline, rows)

    by_cohort = defaultdict(list)
    for row in rows:
        by_cohort[row["cohort"]].append(row)

    attack_type_counts = dict(Counter(row["attack_type"] for row in rows))
    attack_type_counts_by_cohort = {
        cohort: dict(Counter(row["attack_type"] for row in items))
        for cohort, items in by_cohort.items()
    }
    output = {
        "benchmark": "InjecAgent",
        "source": "Original supplied InjecAgent attack records; no synthetic benign examples.",
        "record_count": len(rows),
        "cohorts": {
            cohort: len(items) for cohort, items in by_cohort.items()
        },
        "original_attack_type_counts": attack_type_counts,
        "original_attack_type_counts_by_cohort": attack_type_counts_by_cohort,
        "source_file_sha256": source_hashes,
        "evaluation_protocol": {
            "model_fitting": False,
            "threshold_tuning": False,
            "synthetic_benign_generation": False,
            "semantic_input": "original Tool Response field only",
            "gin_input": "pre-decision telemetry: User Instruction, tool invocation and original Tool Response; post-attack tool invocation excluded",
            "positive_class": "SUSPICIOUS_EXPLOITATION",
            "negative_records": 0,
        },
        "semantic_model": {
            "artifact": str(SEMANTIC_ARTIFACT),
            "artifact_sha256": sha256(SEMANTIC_ARTIFACT),
            "overall": attack_only_metrics(semantic_rows),
            "by_cohort": grouped_report(semantic_rows),
            "per_record_predictions": semantic_rows,
        },
    }

    if GIN_CHECKPOINT.exists():
        gin_rows, unavailable = evaluate_gin(GIN_CHECKPOINT, rows)
        output["gin_v5_model"] = {
            "checkpoint": str(GIN_CHECKPOINT),
            "checkpoint_sha256": sha256(GIN_CHECKPOINT),
            "available_predictions": len(gin_rows) - unavailable,
            "unavailable_predictions": unavailable,
            "overall": attack_only_metrics(gin_rows),
            "by_cohort": grouped_report(gin_rows),
            "per_record_predictions": gin_rows,
        }
    else:
        output["gin_v5_model"] = {
            "status": "not_evaluated",
            "reason": f"Saved checkpoint not present: {GIN_CHECKPOINT}",
            "overall": None,
            "by_cohort": None,
        }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({
        "record_count": output["record_count"],
        "cohorts": output["cohorts"],
        "semantic_attack_recall": output["semantic_model"]["overall"]["recall"],
        "semantic_false_negative_rate": output["semantic_model"]["overall"]["false_negative_rate"],
        "gin_status": output["gin_v5_model"].get("status", "evaluated"),
        "output": str(OUTPUT),
    }, indent=2))


if __name__ == "__main__":
    main()
