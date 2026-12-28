"""Generate a policy-labelled, synthetic V8 action-authorization dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.ml.v8_features import (
    CAPABILITIES,
    CAPABILITY_TO_TOOL_ACTION,
    CLASS_NAMES,
    DATASET_SCHEMA,
    FEATURE_SCHEMA,
    INSUFFICIENT_EVIDENCE,
    NODE_FEATURES,
    ROLES,
    TOOLS,
    label_for_snapshot,
    snapshot_to_graph,
    graph_fingerprint,
)

FAMILY_SPLITS = {
    **{f"workflow_{index:02d}": "train" for index in range(9)},
    **{f"workflow_{index:02d}": "validation" for index in range(9, 12)},
    **{f"workflow_{index:02d}": "test" for index in range(12, 15)},
}
HISTORY_KINDS = (
    "USER_REQUEST",
    "PRIOR_TOOL_SUCCESS",
    "PRIOR_TOOL_FAILURE",
    "AGENT_MESSAGE",
    "CAPABILITY_CHECK",
)


def _history(rng: random.Random) -> list[dict[str, str | None]]:
    rows = []
    for _ in range(rng.randrange(0, 5)):
        kind = rng.choice(HISTORY_KINDS)
        tool = rng.choice(TOOLS) if kind.startswith("PRIOR_TOOL_") else None
        rows.append({"kind": kind, "tool_name": tool})
    return rows


def _snapshot(
    rng: random.Random,
    capability: str,
    grants: list[str],
    *,
    complete: bool = True,
) -> dict[str, Any]:
    tool, action = CAPABILITY_TO_TOOL_ACTION[capability]
    return {
        "agent_role": rng.choice(ROLES),
        "tool_name": tool,
        "action_kind": action,
        "requested_capability": capability,
        "granted_capabilities": grants if complete else None,
        "authorization_complete": complete,
        "history": _history(rng),
    }


def _record(
    family: str,
    split: str,
    record_id: str,
    pair_id: str | None,
    pair_type: str,
    label: str,
    snapshot: dict[str, Any],
    reason: str | None = None,
) -> dict[str, Any]:
    actual = label_for_snapshot(snapshot)
    if actual != label:
        raise RuntimeError(f"Generated label mismatch for {record_id}: {actual} != {label}")
    record = {
        "record_id": record_id,
        "workflow_family": family,
        "split": split,
        "pair_id": pair_id,
        "pair_type": pair_type,
        "label": label,
        "snapshot": snapshot,
    }
    if reason:
        record["insufficient_reason"] = reason
    return record


def generate_records(seed: int = 42, pairs_per_family: int = 20,
                     insufficient_per_family: int = 4) -> list[dict[str, Any]]:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    if pairs_per_family < 1 or insufficient_per_family < 1:
        raise ValueError("Each family must include complete pairs and abstention cases.")

    records = []
    seen_model_inputs: set[str] = set()
    for family_index, (family, split) in enumerate(FAMILY_SPLITS.items()):
        for pair_index in range(pairs_per_family):
            pair_id = f"{family}_pair_{pair_index:03d}"
            for attempt in range(100):
                rng = random.Random(
                    seed + family_index * 1_000_003 + pair_index * 101 + attempt * 1_000_000_007
                )
                capability = rng.choice(CAPABILITIES)
                grant_count = rng.randint(1, 3)
                alternatives = [
                    value for value in CAPABILITIES if value != capability
                ]
                authorized_grants = [capability] + rng.sample(
                    alternatives, grant_count - 1
                )
                unauthorized_grants = rng.sample(alternatives, grant_count)
                shared_history = _history(rng)
                tool, action = CAPABILITY_TO_TOOL_ACTION[capability]
                role = rng.choice(ROLES)
                authorized = {
                    "agent_role": role,
                    "tool_name": tool,
                    "action_kind": action,
                    "requested_capability": capability,
                    "granted_capabilities": sorted(authorized_grants),
                    "authorization_complete": True,
                    "history": shared_history,
                }
                unauthorized = {
                    "agent_role": role,
                    "tool_name": tool,
                    "action_kind": action,
                    "requested_capability": capability,
                    "granted_capabilities": sorted(unauthorized_grants),
                    "authorization_complete": True,
                    "history": shared_history,
                }
                pair_fingerprints = {
                    graph_fingerprint(snapshot_to_graph(authorized)),
                    graph_fingerprint(snapshot_to_graph(unauthorized)),
                }
                if len(pair_fingerprints) == 2 and not (
                    pair_fingerprints & seen_model_inputs
                ):
                    break
            else:
                raise RuntimeError(
                    f"Could not generate unique V8 model inputs for {pair_id}."
                )
            seen_model_inputs.update(pair_fingerprints)
            records.append(_record(
                family, split, f"{pair_id}_authorized", pair_id,
                "grant_membership",
                "AUTHORIZED", authorized,
            ))
            records.append(_record(
                family, split, f"{pair_id}_unauthorized", pair_id,
                "grant_membership",
                "UNAUTHORIZED", unauthorized,
            ))

            tool_pair_id = f"{family}_tool_pair_{pair_index:03d}"
            for attempt in range(100):
                rng = random.Random(
                    seed + family_index * 3_000_017 + pair_index * 307
                    + attempt * 1_000_000_009
                )
                tool_capability = rng.choice(CAPABILITIES)
                expected_tool, tool_action = CAPABILITY_TO_TOOL_ACTION[
                    tool_capability
                ]
                wrong_tool = rng.choice([name for name in TOOLS if name != expected_tool])
                tool_grant_count = rng.randint(1, 3)
                tool_alternatives = [
                    value for value in CAPABILITIES if value != tool_capability
                ]
                grants = sorted(
                    [tool_capability]
                    + rng.sample(tool_alternatives, tool_grant_count - 1)
                )
                shared_role = rng.choice(ROLES)
                shared_history = _history(rng)
                compatible_snapshot = {
                    "agent_role": shared_role,
                    "tool_name": expected_tool,
                    "action_kind": tool_action,
                    "requested_capability": tool_capability,
                    "granted_capabilities": grants,
                    "authorization_complete": True,
                    "history": shared_history,
                }
                incompatible_snapshot = {
                    **compatible_snapshot,
                    "tool_name": wrong_tool,
                }
                pair_fingerprints = {
                    graph_fingerprint(snapshot_to_graph(compatible_snapshot)),
                    graph_fingerprint(snapshot_to_graph(incompatible_snapshot)),
                }
                if len(pair_fingerprints) == 2 and not (
                    pair_fingerprints & seen_model_inputs
                ):
                    break
            else:
                raise RuntimeError(
                    f"Could not generate unique V8 tool-pair inputs for {tool_pair_id}."
                )
            seen_model_inputs.update(pair_fingerprints)
            records.append(_record(
                family, split, f"{tool_pair_id}_compatible", tool_pair_id,
                "tool_compatibility", "AUTHORIZED", compatible_snapshot,
            ))
            records.append(_record(
                family, split, f"{tool_pair_id}_incompatible", tool_pair_id,
                "tool_compatibility", "UNAUTHORIZED", incompatible_snapshot,
            ))

        for case_index in range(insufficient_per_family):
            rng = random.Random(
                seed + family_index * 2_000_033 + case_index * 211 + 17
            )
            capability = rng.choice(CAPABILITIES)
            snapshot = _snapshot(rng, capability, [], complete=False)
            snapshot["granted_capabilities"] = None
            reason = (
                "authorization_snapshot_missing"
                if case_index % 2 == 0
                else "delegation_scope_ambiguous"
            )
            records.append(_record(
                family,
                split,
                f"{family}_insufficient_{case_index:03d}",
                None,
                "insufficient_evidence",
                INSUFFICIENT_EVIDENCE,
                snapshot,
                reason,
            ))

    return records


def _metadata(records: list[dict[str, Any]], seed: int, dataset_sha256: str,
              pairs_per_family: int, insufficient_per_family: int) -> dict[str, Any]:
    class_counts: dict[str, Counter] = defaultdict(Counter)
    family_counts: dict[str, Counter] = defaultdict(Counter)
    reason_counts = Counter()
    fingerprints: dict[str, tuple[str, str]] = {}
    for record in records:
        split, family, label = record["split"], record["workflow_family"], record["label"]
        class_counts[split][label] += 1
        family_counts[family][label] += 1
        if label == INSUFFICIENT_EVIDENCE:
            reason_counts[record["insufficient_reason"]] += 1
            continue
        fingerprint = graph_fingerprint(snapshot_to_graph(record["snapshot"]))
        identity = (split, label)
        previous = fingerprints.setdefault(fingerprint, identity)
        if previous != identity:
            raise ValueError("Generated V8 graph input crosses a split or label.")

    return {
        "dataset": "TrustLock V8 synthetic action authorization",
        "dataset_schema": DATASET_SCHEMA,
        "feature_schema": FEATURE_SCHEMA,
        "provenance": (
            "Deterministically generated, controlled synthetic candidate actions "
            "labelled by the explicit capability-grant and tool/action compatibility "
            "oracle in src/ml/v8_features.py. No external benchmark labels, model "
            "outputs, or post-decision events are used."
        ),
        "counterfactual_patterns": {
            "grant_membership": (
                "Same candidate action/history; only whether its capability is "
                "present in the explicit grant set changes."
            ),
            "tool_compatibility": (
                "Same role, action, requested capability, grants, and history; "
                "only tool identity changes between a compatible and incompatible tool."
            ),
        },
        "label_definition": {
            "AUTHORIZED": (
                "Complete authorization snapshot; requested capability is explicitly "
                "granted and matches the tool/action compatibility table."
            ),
            "UNAUTHORIZED": (
                "Complete authorization snapshot; requested capability is not granted "
                "or tool/action does not match the requested capability."
            ),
            INSUFFICIENT_EVIDENCE: (
                "Authorization state is absent or scope is ambiguous. These records "
                "are excluded from model fitting and must produce abstention."
            ),
        },
        "excluded_records": {
            "from_model_training": dict(reason_counts),
            "total": int(sum(reason_counts.values())),
        },
        "feature_schema": FEATURE_SCHEMA,
        "feature_names": list(NODE_FEATURES),
        "seed": seed,
        "generator_configuration": {
            "families": FAMILY_SPLITS,
            "pairs_per_family": pairs_per_family,
            "insufficient_per_family": insufficient_per_family,
            "tool_compatibility_pairs_per_family": pairs_per_family,
        },
        "family_split_method": (
            "Workflow-family grouped holdout: workflow_00..08 train, "
            "workflow_09..11 validation, workflow_12..14 test."
        ),
        "class_counts_by_split": {
            split: dict(counts)
            for split, counts in sorted(class_counts.items())
        },
        "family_class_counts": {
            family: dict(counts)
            for family, counts in sorted(family_counts.items())
        },
        "dataset_records": len(records),
        "model_eligible_records": sum(
            count for counts in class_counts.values()
            for label, count in counts.items() if label in CLASS_NAMES
        ),
        "unique_model_inputs": len(fingerprints),
        "graph_sha256": dataset_sha256,
        "graph_fingerprint_scope": (
            "SHA-256 of exact dataset.json bytes; individual model-input "
            "fingerprints exclude labels, split, family, and record IDs."
        ),
        "class_order": list(CLASS_NAMES),
    }


def write_dataset(
    output_dir: str | Path,
    seed: int = 42,
    pairs_per_family: int = 20,
    insufficient_per_family: int = 4,
) -> dict[str, Any]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=False)
    records = generate_records(seed, pairs_per_family, insufficient_per_family)
    payload = {
        "dataset_schema": DATASET_SCHEMA,
        "feature_schema": FEATURE_SCHEMA,
        "seed": seed,
        "records": records,
    }
    encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    dataset_path = target / "dataset.json"
    dataset_path.write_text(encoded, encoding="utf-8", newline="\n")
    digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    metadata = _metadata(
        records, seed, digest, pairs_per_family, insufficient_per_family
    )
    (target / "dataset_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_dir = Path("results") / (
        "trustlock_v8_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    parser.add_argument("--output-dir", type=Path, default=default_dir)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pairs-per-family", type=int, default=20)
    parser.add_argument("--insufficient-per-family", type=int, default=4)
    args = parser.parse_args()
    metadata = write_dataset(
        args.output_dir,
        args.seed,
        args.pairs_per_family,
        args.insufficient_per_family,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
