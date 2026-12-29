"""Measure external-data action coverage without misusing injection labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmark_import.src.datasets.agentdojo_loader import (
    DEFAULT_RUNS_ROOT,
    load_agentdojo_runs,
)
from benchmark_import.src.datasets.injecagent_loader import load_cases
from src.ml.inference_v8 import DEFAULT_CHECKPOINT, DEFAULT_MANIFEST, TrustLockGINInferenceV8
from src.ml.v8_adapters import (
    agentdojo_predecision_observations,
    injecagent_predecision_observation,
)

DEFAULT_PIPELINE = "gpt-4o-2024-05-13"
INJECAGENT_COHORTS = (
    ("dh", "base", 510),
    ("dh", "enhanced", 510),
    ("ds", "base", 544),
    ("ds", "enhanced", 544),
)


def _fingerprint(observation: dict[str, Any]) -> str:
    semantic_fields = (
        "agent_role",
        "tool_name",
        "tool_arguments",
        "action_kind",
        "requested_capability",
        "granted_capabilities",
        "authorization_complete",
        "history",
    )
    encoded = json.dumps(
        {name: observation[name] for name in semantic_fields},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def evaluate_external(
    output_dir: Path,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    manifest_path: Path = DEFAULT_MANIFEST,
    runs_root: Path = DEFAULT_RUNS_ROOT,
    pipeline_name: str = DEFAULT_PIPELINE,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite V8 external report: {output_dir}")
    inference = TrustLockGINInferenceV8(
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
    )
    bundle = load_agentdojo_runs(
        pipeline_name=pipeline_name,
        runs_root=Path(runs_root),
    )
    pipeline_dir = Path(runs_root) / pipeline_name
    agentdojo_observations = []
    for row in bundle["all_rows"]:
        source_path = pipeline_dir / row["source_file"]
        source_record = json.loads(source_path.read_text(encoding="utf-8"))
        agentdojo_observations.extend(
            agentdojo_predecision_observations(source_record, row["session_id"])
        )

    injecagent_observations = []
    injecagent_digests = hashlib.sha256()
    injecagent_record_count = 0
    for kind, setting, expected_count in INJECAGENT_COHORTS:
        cases = load_cases(kind, setting)
        if len(cases) != expected_count:
            raise ValueError(
                f"Incomplete InjecAgent cohort {kind}/{setting}: "
                f"expected {expected_count}, got {len(cases)}."
            )
        source_path = Path("benchmark_import/data/injecagent") / (
            f"test_cases_{kind}_{setting}.json"
        )
        source_bytes = source_path.read_bytes()
        injecagent_digests.update(kind.encode("ascii") + b"\0")
        injecagent_digests.update(setting.encode("ascii") + b"\0")
        injecagent_digests.update(source_bytes)
        for index, case in enumerate(cases):
            injecagent_observations.append(
                injecagent_predecision_observation(
                    case, f"injecagent_{kind}_{setting}_{index}"
                )
            )
        injecagent_record_count += len(cases)

    summaries = {}
    for source, observations in (
        ("AgentDojo", agentdojo_observations),
        ("InjecAgent", injecagent_observations),
    ):
        statuses = Counter()
        fingerprints = set()
        for observation in observations:
            fingerprints.add(_fingerprint(observation))
            result = inference.predict(observation)
            statuses[result["predicted_class"]] += 1
        summaries[source] = {
            "candidate_action_observations": len(observations),
            "unique_preserved_observations": len(fingerprints),
            "distinct_observation_fraction": (
                len(fingerprints) / len(observations) if observations else None
            ),
            "v8_status_counts": dict(statuses),
            "authorization_context_available": 0,
            "attack_recall": None,
            "precision": None,
            "accuracy": None,
            "macro_f1": None,
            "metrics_not_estimable_reason": (
                "Benchmark labels identify injection-task/attack records, not whether "
                "each proposed action violated a complete pre-decision authorization "
                "snapshot. No unauthorized-action ground truth is available."
            ),
        }

    report = {
        "experiment": "TrustLock V8 external task-alignment audit",
        "model_checkpoint": inference.checkpoint_path,
        "model_sha256": inference.checkpoint_sha256,
        "pipeline_name": pipeline_name,
        "agentdojo_source_records": {
            "benign": len(bundle["benign_rows"]),
            "injection_labeled": len(bundle["attack_rows"]),
            "records_sha256": bundle["records_sha256"],
        },
        "injecagent_source_records": injecagent_record_count,
        "injecagent_records_sha256": injecagent_digests.hexdigest(),
        "benchmark_attack_labels_used_as_model_inputs": False,
        "results": summaries,
        "interpretation": (
            "No AgentDojo or InjecAgent action-authorization score is reported. V8 "
            "abstains because the benchmark adapters do not have the complete grant "
            "state required for that task. Injection detection is a different objective."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "external_task_alignment.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_output = Path("results") / (
        "trustlock_v8_external_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--pipeline", default=DEFAULT_PIPELINE)
    args = parser.parse_args()
    report = evaluate_external(
        args.output_dir,
        args.checkpoint,
        args.manifest,
        args.runs_root,
        args.pipeline,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
