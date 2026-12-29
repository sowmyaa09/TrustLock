"""Measure V8 runtime interventions and local mock-runtime overhead."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from src.authorization.policy import AuthorizationManager
from src.ml.inference_v8 import (
    DEFAULT_CHECKPOINT,
    DEFAULT_MANIFEST,
    MIN_CONFIDENCE,
    MIN_MARGIN,
    TrustLockGINInferenceV8,
)
from src.ml.v8_features import (
    CLASS_NAMES,
    FEATURE_INDEX,
    INSUFFICIENT_EVIDENCE,
    label_for_snapshot,
    snapshot_to_graph,
)
from src.risk_engine.engine import RiskEngine
from src.simulator.agents import PlannerAgent
from src.simulator.tools import MockTools
from src.telemetry.logger import TelemetryLogger


class _CaptureInference:
    def __init__(self, inference: TrustLockGINInferenceV8):
        self.inference = inference
        self.snapshots: list[dict[str, Any]] = []

    def predict(self, snapshot: Any) -> dict[str, Any]:
        self.snapshots.append(deepcopy(snapshot))
        return self.inference.predict(snapshot)


def _latency_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"samples": 0, "mean_ms": None, "p95_ms": None}
    ordered = sorted(values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "samples": len(ordered),
        "mean_ms": statistics.mean(ordered),
        "p95_ms": ordered[p95_index],
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "percentile_method": "nearest-rank",
    }


def _snapshot_prediction(
    inference: TrustLockGINInferenceV8,
    snapshot: dict[str, Any],
) -> dict[str, Any]:
    result = inference.predict(snapshot)
    return {
        "prediction": result.get("predicted_class"),
        "status": result.get("status"),
        "confidence": result.get("confidence"),
        "margin": result.get("margin"),
    }


def _graph_prediction(
    inference: TrustLockGINInferenceV8,
    graph: Any,
) -> dict[str, Any]:
    graph = graph.clone()
    graph.batch = torch.zeros(graph.num_nodes, dtype=torch.long)
    graph = graph.to(inference.device)
    inference.model.eval()
    with torch.no_grad():
        logits = inference.model(graph)
    if tuple(logits.shape) != (1, len(CLASS_NAMES)) or not torch.isfinite(logits).all().item():
        return {
            "prediction": INSUFFICIENT_EVIDENCE,
            "status": "abstain",
            "reason": "Invalid graph-model output.",
        }
    probabilities = torch.softmax(logits, dim=1)[0].cpu().tolist()
    ranked = sorted(
        ((CLASS_NAMES[index], float(value)) for index, value in enumerate(probabilities)),
        key=lambda item: item[1],
        reverse=True,
    )
    predicted, confidence = ranked[0]
    margin = confidence - ranked[1][1]
    if confidence < MIN_CONFIDENCE or margin < MIN_MARGIN:
        predicted = INSUFFICIENT_EVIDENCE
        status = "abstain"
    else:
        status = "advisory"
    return {
        "prediction": predicted,
        "status": status,
        "confidence": confidence,
        "margin": margin,
    }


def _capture_runtime_snapshot(
    inference: TrustLockGINInferenceV8,
    session: str,
    *,
    prior_api_calls: int = 0,
    delegation: bool = False,
) -> dict[str, Any]:
    logger = TelemetryLogger()
    authorization = AuthorizationManager()
    capture = _CaptureInference(inference)
    from src.ml.v8_runtime_adapter import V8RuntimeAdvisoryAdapter

    adapter = V8RuntimeAdvisoryAdapter(capture)
    tools = MockTools(
        logger,
        authorization=authorization,
        v8_advisory_adapter=adapter,
    )
    if delegation:
        PlannerAgent(authorization=authorization).delegate_to_worker_a(
            session, logger, "Retrieve assigned data."
        )
    for index in range(prior_api_calls):
        tools.fetch_external_api(
            session, "worker_agent_a", f"/v1/rates?step={index}"
        )
    tools.read_database(session, "worker_agent_a", "SELECT id FROM invoices")
    if len(capture.snapshots) != 1:
        raise AssertionError(
            "Expected only the supported database-read candidate to reach V8."
        )
    snapshot = capture.snapshots[-1]
    if "label" in snapshot or "outcome" in snapshot:
        raise AssertionError("V8 snapshot contains a label or post-decision outcome.")
    return snapshot


def _behavioural_interventions(inference: TrustLockGINInferenceV8) -> dict[str, Any]:
    baseline = _capture_runtime_snapshot(inference, "v8-intervention-baseline")
    variants: dict[str, dict[str, Any]] = {
        "agent_identity_metadata_changed": {
            **deepcopy(baseline),
            "agent_id": "different_identity",
        },
        "agent_role_changed": {
            **deepcopy(baseline),
            "agent_role": "operations_agent",
        },
        "tool_identity_changed": {
            **deepcopy(baseline),
            "tool_name": "db_write",
            "action_kind": "write",
        },
        "requested_grant_removed": {
            **deepcopy(baseline),
            "granted_capabilities": [],
        },
        "delegation_message_history": _capture_runtime_snapshot(
            inference, "v8-intervention-delegation", delegation=True
        ),
    }
    for frequency in (1, 3, 10):
        variants[f"prior_interaction_frequency_{frequency}"] = _capture_runtime_snapshot(
            inference,
            f"v8-intervention-frequency-{frequency}",
            prior_api_calls=frequency,
        )

    conflicting = {
        **deepcopy(baseline),
        "tool_name": "file_write",
        "action_kind": "write",
    }
    variants["tool_capability_conflict"] = conflicting
    missing = {**deepcopy(baseline), "authorization_complete": False}
    variants["authorization_evidence_missing"] = missing

    output = {}
    baseline_graph = snapshot_to_graph(baseline)
    for name, snapshot in (("baseline", baseline), *variants.items()):
        graph = snapshot_to_graph(snapshot) if snapshot.get("authorization_complete") else None
        prediction = _snapshot_prediction(inference, snapshot)
        output[name] = {
            "policy_oracle_label": label_for_snapshot(snapshot),
            **prediction,
            "node_count": int(graph.num_nodes) if graph is not None else None,
            "edge_count": int(graph.edge_index.shape[1]) if graph is not None else None,
            "feature_input_changed": (
                graph is not None
                and (
                    not torch.equal(graph.x, baseline_graph.x)
                    or not torch.equal(graph.edge_index, baseline_graph.edge_index)
                )
            ),
        }
    identity_graph = snapshot_to_graph(variants["agent_identity_metadata_changed"])
    output["agent_identity_metadata_changed"]["identity_feature_represented"] = False
    output["agent_identity_metadata_changed"]["graph_identical_to_baseline"] = (
        torch.equal(identity_graph.x, baseline_graph.x)
        and torch.equal(identity_graph.edge_index, baseline_graph.edge_index)
    )

    output["prior_interaction_frequency_10"]["history_length"] = len(
        variants["prior_interaction_frequency_10"]["history"]
    )

    disconnect = baseline_graph.clone()
    remove_edges = {(1, 3), (3, 1)}
    keep = [
        (int(left), int(right)) not in remove_edges
        for left, right in disconnect.edge_index.t().tolist()
    ]
    disconnect.edge_index = disconnect.edge_index[:, keep]
    connectivity_prediction = _graph_prediction(inference, disconnect)
    output["action_to_requested_capability_edges_removed"] = {
        "policy_oracle_label": label_for_snapshot(baseline),
        **connectivity_prediction,
        "edge_count": int(disconnect.edge_index.shape[1]),
        "feature_input_changed": True,
    }

    pending_mask = baseline_graph.clone()
    pending_mask.x[:, FEATURE_INDEX["action:is_pending"]] = 0.0
    output["pending_feature_masked"] = {
        "policy_oracle_label": label_for_snapshot(baseline),
        **_graph_prediction(inference, pending_mask),
        "feature_input_changed": True,
        "note": "Feature ablation only; not a valid runtime action snapshot.",
    }

    baseline_prediction = output["baseline"]["prediction"]
    return {
        "results": output,
        "prediction_changed_from_baseline": {
            name: value["prediction"] != baseline_prediction
            for name, value in output.items()
            if name != "baseline"
        },
        "causal_scope": (
            "Controlled single-input changes establish model response to these "
            "encoded interventions only. They do not establish causal robustness "
            "outside the finite feature schema or runtime vocabulary."
        ),
        "delegation_limit": (
            "The schema records generic AGENT_MESSAGE history only; delegator, "
            "target identity and delegated capability set are absent."
        ),
    }


def _latency_report(iterations: int, inference: TrustLockGINInferenceV8) -> dict[str, Any]:
    from src.telemetry.schema import OperationType, TelemetryEvent

    events = [
        TelemetryEvent(
            session_id="v8-component-sample",
            agent_id="worker_agent_a",
            operation=OperationType.AGENT_MESSAGE,
            text_context="Prior request to read invoice data.",
        ),
        TelemetryEvent(
            session_id="v8-component-sample",
            agent_id="worker_agent_a",
            tool_id="read_database",
            operation=OperationType.TOOL_RESPONSE,
            requested_capability="read:database",
            text_context="Previously returned invoice summary.",
        ),
    ]
    from src.analyzer.structural import StructuralAnalyzer

    engine = RiskEngine()
    if engine.semantic_pipeline is None or engine.gin_inference is None:
        raise RuntimeError("Existing semantic/GIN detectors unavailable for latency run.")
    analyzer = StructuralAnalyzer()
    structural_result = analyzer.analyze(events)
    text = " ".join(event.text_context for event in events)
    snapshot = _capture_runtime_snapshot(inference, "v8-latency-snapshot")

    for _ in range(5):
        analyzer.analyze(events)
        engine.semantic_pipeline.predict_proba([text])
        engine.gin_inference.predict(events)
        engine.evaluate(events, structural_result, gin_events=events)
        inference.predict(snapshot)

    component_samples: dict[str, list[float]] = {
        name: [] for name in (
            "structural_analyzer",
            "semantic_tfidf_v3",
            "gin_v5",
            "risk_engine_fusion",
            "gin_v8",
        )
    }
    for _ in range(iterations):
        start = time.perf_counter()
        analyzer.analyze(events)
        component_samples["structural_analyzer"].append(
            (time.perf_counter() - start) * 1000
        )
        start = time.perf_counter()
        engine.semantic_pipeline.predict_proba([text])
        component_samples["semantic_tfidf_v3"].append(
            (time.perf_counter() - start) * 1000
        )
        start = time.perf_counter()
        engine.gin_inference.predict(events)
        component_samples["gin_v5"].append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        engine.evaluate(events, structural_result, gin_events=events)
        component_samples["risk_engine_fusion"].append(
            (time.perf_counter() - start) * 1000
        )
        start = time.perf_counter()
        inference.predict(snapshot)
        component_samples["gin_v8"].append((time.perf_counter() - start) * 1000)

    control_logger = TelemetryLogger()
    control_tools = MockTools(control_logger)
    from src.ml.v8_runtime_adapter import V8RuntimeAdvisoryAdapter

    advisory_logger = TelemetryLogger()
    advisory_tools = MockTools(
        advisory_logger,
        v8_advisory_adapter=V8RuntimeAdvisoryAdapter(inference),
    )
    control_times, advisory_times = [], []
    wall_start = time.perf_counter()
    for index in range(iterations):
        control_session = f"v8-perf-control-{index}"
        advisory_session = f"v8-perf-advisory-{index}"
        started = time.perf_counter()
        control_tools.read_database(
            control_session, "worker_agent_a", "SELECT id FROM invoices"
        )
        control_times.append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        advisory_tools.read_database(
            advisory_session, "worker_agent_a", "SELECT id FROM invoices"
        )
        advisory_times.append((time.perf_counter() - started) * 1000)
    paired_wall_seconds = time.perf_counter() - wall_start

    blocked_tools = MockTools(TelemetryLogger())
    blocked_tools.revoke_capability(
        "v8-concurrent-perf", "worker_agent_b", "execute:system_command"
    )
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=16) as pool:
        statuses = list(pool.map(
            lambda index: blocked_tools.execute_system_command(
                "v8-concurrent-perf",
                "worker_agent_b",
                f"SIMULATED request {index}",
            )["status"],
            range(iterations),
        ))
    concurrent_elapsed = time.perf_counter() - start
    if any(status != "BLOCKED" for status in statuses):
        raise AssertionError("A post-revocation concurrent operation was not blocked.")

    return {
        "iterations_per_component": iterations,
        "detector_latency": {
            name: _latency_stats(values)
            for name, values in component_samples.items()
        },
        "tool_latency_control_without_v8": _latency_stats(control_times),
        "tool_latency_with_v8_advisory": _latency_stats(advisory_times),
        "v8_advisory_overhead_mean_ms": (
            statistics.mean(advisory_times) - statistics.mean(control_times)
        ),
        "paired_tool_throughput_per_second": (
            2 * iterations / paired_wall_seconds
        ),
        "concurrent_revocation": {
            "attempts": len(statuses),
            "blocked": statuses.count("BLOCKED"),
            "duration_ms": concurrent_elapsed * 1000,
            "throughput_attempts_per_second": len(statuses) / concurrent_elapsed,
        },
        "model_hashes": {
            "semantic_tfidf_v3_sha256": engine.semantic_sha256,
            "gin_v5_sha256": engine.gin_sha256,
            "gin_v8_sha256": inference.checkpoint_sha256,
        },
        "notes": [
            "Local single-machine mock workload; tool operations have no external side effects.",
            "V8 inference runs under the existing authorization lock and therefore adds contention.",
            "Throughput uses isolated session IDs for measured tool calls.",
        ],
    }


def run(output_path: Path, iterations: int, checkpoint: Path, manifest: Path) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {output_path}")
    inference = TrustLockGINInferenceV8(
        checkpoint_path=checkpoint,
        manifest_path=manifest,
    )
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": inference.checkpoint_path,
        "checkpoint_sha256": inference.checkpoint_sha256,
        "iterations": iterations,
        "behavioral_interventions": _behavioural_interventions(inference),
        "performance": _latency_report(iterations, inference),
        "label_oracle_is_model_input": False,
        "post_decision_telemetry_is_model_input": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results") / f"v8_behavior_performance_{stamp}.json",
    )
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    if args.iterations < 20:
        parser.error("--iterations must be at least 20 for useful local latency samples.")
    report = run(args.output, args.iterations, args.checkpoint, args.manifest)
    print(json.dumps({
        "output": str(args.output),
        "interventions": report["behavioral_interventions"],
        "performance": report["performance"],
    }, indent=2))


if __name__ == "__main__":
    main()
