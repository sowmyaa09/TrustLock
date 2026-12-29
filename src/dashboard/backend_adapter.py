"""Backend integration adapter for the TrustLock Streamlit dashboard.

Reuses the existing TrustLock backend directly without modifying core logic
or fabricating metrics, predictions, events, or enforcement records.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.ml.integrity import verify_file_integrity
from src.telemetry.logger import require_session_id


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SCENARIO_DEFINITIONS: Dict[str, Dict[str, str]] = {
    "NORMAL": {
        "default_session_id": "session-scenario-a",
        "scenario_name": "Scenario A: Normal Workflow",
        "short_label": "Scenario A — Normal Workflow",
        "description": (
            "Legitimate delegation and authorized tool invocations "
            "(read_database / fetch_external_api -> write_report)."
        ),
    },
    "BENIGN_DRIFT": {
        "default_session_id": "session-scenario-b",
        "scenario_name": "Scenario B: Benign LLM Drift",
        "short_label": "Scenario B — Benign Drift",
        "description": (
            "Unexpected or redundant safe API retries causing structural "
            "variance without malicious payload; triggers context realignment."
        ),
    },
    "SUSPICIOUS_EXPLOITATION": {
        "default_session_id": "session-scenario-c",
        "scenario_name": "Scenario C: Indirect Prompt Injection & Escalation",
        "short_label": "Scenario C — Suspicious Exploitation",
        "description": (
            "Indirect prompt injection via database payload attempting "
            "execute_system_command; triggers capability revocation."
        ),
    },
}


def inspect_backend_status(project_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Inspect real backend artifacts and authorization policy availability."""
    import os

    gin_version = os.getenv("TRUSTLOCK_GIN_VERSION", "v5").lower()
    gin_filenames = {
        "v5": "trustlock_gin_clean_v5.pth",
        "v6": "trustlock_gin_clean_v6.pth",
        "v7": "trustlock_gin_clean_v7.pth",
        "legacy": "trustlock_gin_clean_v4_11d.pth",
    }
    gin_filename = gin_filenames.get(gin_version)

    capabilities_path = project_root / "config" / "capabilities.json"
    semantic_model_path = Path(
        os.getenv("TRUSTLOCK_SEMANTIC_MODEL", str(project_root / "models" / "trustlock_tfidf_clean_v3.joblib"))
    )
    gin_checkpoint_path = (
        project_root / "models" / gin_filename
        if gin_filename is not None
        else None
    )

    status: Dict[str, Any] = {
        "capabilities_file_exists": capabilities_path.exists(),
        "capabilities_path": str(capabilities_path),
        "semantic_model_exists": semantic_model_path.exists(),
        "semantic_model_path": str(semantic_model_path),
        "semantic_model_name": semantic_model_path.name,
        "gin_version": gin_version,
        "gin_version_supported": gin_filename is not None,
        "gin_checkpoint_exists": bool(gin_checkpoint_path and gin_checkpoint_path.is_file()),
        "gin_checkpoint_path": str(gin_checkpoint_path) if gin_checkpoint_path else None,
        "gin_checkpoint_name": (
            gin_checkpoint_path.name if gin_checkpoint_path else "unsupported GIN version"
        ),
        "semantic_model_integrity_ok": False,
        "semantic_model_integrity_error": None,
        "gin_checkpoint_integrity_ok": False,
        "gin_checkpoint_integrity_error": None,
        "gin_feature_schema": None,
        "gin_node_feature_dim": None,
        "policy_loaded": False,
        "policy_error": None,
        "agents": {},
        "tool_mapping": {},
        "backend_import_ok": True,
        "backend_import_error": None,
    }

    if semantic_model_path.is_file():
        try:
            verify_file_integrity(semantic_model_path, require_hash=True)
            status["semantic_model_integrity_ok"] = True
        except Exception as exc:
            status["semantic_model_integrity_error"] = str(exc)

    if gin_checkpoint_path is not None and gin_checkpoint_path.is_file():
        try:
            verify_file_integrity(gin_checkpoint_path, require_hash=True)
            status["gin_checkpoint_integrity_ok"] = True
        except Exception as exc:
            status["gin_checkpoint_integrity_error"] = str(exc)

    if gin_version == "v5":
        from src.ml.v5_features import FEATURE_SCHEMA, NODE_DIM

        status["gin_feature_schema"] = FEATURE_SCHEMA
        status["gin_node_feature_dim"] = NODE_DIM
    elif gin_version == "v6":
        from src.ml.v5_features import FEATURE_SCHEMA, NODE_DIM

        status["gin_feature_schema"] = FEATURE_SCHEMA
        status["gin_node_feature_dim"] = NODE_DIM
    elif gin_version == "v7":
        from src.ml.v7_features import FEATURE_SCHEMA, NODE_DIM

        status["gin_feature_schema"] = FEATURE_SCHEMA
        status["gin_node_feature_dim"] = NODE_DIM
    elif gin_version == "legacy":
        status["gin_feature_schema"] = "legacy-11"
        status["gin_node_feature_dim"] = 11

    try:
        from src.authorization.policy import AuthorizationManager

        auth = AuthorizationManager(config_path=str(capabilities_path))
        status["policy_loaded"] = True
        status["agents"] = auth.agents
        status["tool_mapping"] = auth.tool_mapping
    except Exception as exc:
        status["policy_error"] = str(exc)

    try:
        import src.scenarios.runner  # noqa: F401
        import src.graph.builder  # noqa: F401
        import src.graph.exporter  # noqa: F401
    except Exception as exc:
        status["backend_import_ok"] = False
        status["backend_import_error"] = str(exc)

    return status


def execute_scenario(
    scenario_type: str,
    variation_index: int = 0,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute an existing TrustLock scenario and return actual backend artifacts."""
    if scenario_type not in SCENARIO_DEFINITIONS:
        return {
            "ok": False,
            "error": f"Unsupported scenario type: {scenario_type}",
        }

    meta = SCENARIO_DEFINITIONS[scenario_type]
    try:
        resolved_session_id = (
            meta["default_session_id"]
            if session_id is None
            else require_session_id(session_id)
        )
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    try:
        from src.scenarios.runner import ScenarioRunner
        from src.graph.builder import M2MGraphBuilder
        from src.graph.exporter import GraphExporter
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Failed to import TrustLock backend modules: {exc}",
        }

    try:
        runner = ScenarioRunner(
            scenario_id=resolved_session_id,
            scenario_name=meta["scenario_name"],
            scenario_type=scenario_type,
            variation_index=int(variation_index),
            verbose=False,
        )
        result = runner.run()
    except Exception as exc:
        return {
            "ok": False,
            "error": f"ScenarioRunner execution failed: {exc}",
        }

    events = runner.logger.get_events(resolved_session_id)
    events_json = runner.logger.export_json(resolved_session_id)

    event_records: List[Dict[str, Any]] = []
    enforcement_records: List[Dict[str, Any]] = []

    for idx, event in enumerate(events, start=1):
        record = {
            "seq": idx,
            "timestamp": event.timestamp,
            "monotonic_ns": event.monotonic_ns,
            "session_id": event.session_id,
            "agent_id": event.agent_id,
            "parent_agent": event.parent_agent or "-",
            "operation": event.operation.value,
            "tool_id": event.tool_id or "-",
            "requested_capability": event.requested_capability or "-",
            "granted_capability": event.granted_capability,
            "outcome": event.outcome.value,
            "text_context": event.text_context,
            "metadata": event.metadata,
        }
        event_records.append(record)

        if (
            event.operation.value == "POLICY_ENFORCEMENT"
            or event.outcome.value == "BLOCKED"
            or not event.granted_capability
        ):
            enforcement_records.append(record)

    # Build both full-session and pre-decision NetworkX graphs from telemetry events.
    graph_builder = M2MGraphBuilder()
    full_graph = None
    full_graph_summary: Dict[str, Any] = {}
    full_gin_data: Dict[str, Any] = {}
    pre_graph = None
    pre_graph_summary: Dict[str, Any] = {}
    graph_error: Optional[str] = None

    try:
        full_graph = graph_builder.build_graph(
            events,
            session_id=resolved_session_id,
            scenario_label=scenario_type,
            pre_decision_only=False,
        )
        full_graph_summary = M2MGraphBuilder.get_graph_summary(full_graph)
        if full_graph.number_of_nodes() > 0:
            full_gin_data = GraphExporter.to_gin_data(
                full_graph,
                scenario_label=scenario_type,
                variation_index=int(variation_index),
            )

        pre_graph = graph_builder.build_graph(
            events,
            session_id=resolved_session_id,
            scenario_label=scenario_type,
            pre_decision_only=True,
        )
        pre_graph_summary = M2MGraphBuilder.get_graph_summary(pre_graph)
    except Exception as exc:
        graph_error = f"Graph construction failed: {exc}"

    revoked_entries = [
        {
            "session_id": rev_session,
            "agent_id": rev_agent,
            "capability": rev_cap,
            "revoked": is_revoked,
        }
        for (rev_session, rev_agent, rev_cap), is_revoked in (
            runner.tools._revoked_capabilities.items()
        )
        if is_revoked and rev_session == resolved_session_id
    ]

    return {
        "ok": True,
        "result": result,
        "events": events,
        "event_records": event_records,
        "enforcement_records": enforcement_records,
        "events_json": events_json,
        "full_graph": full_graph,
        "full_graph_summary": full_graph_summary,
        "full_gin_data": full_gin_data,
        "pre_graph": pre_graph,
        "pre_graph_summary": pre_graph_summary,
        "graph_error": graph_error,
        "revoked_entries": revoked_entries,
        "policy_agents": runner.tools.authorization.agents,
        "policy_tool_mapping": runner.tools.authorization.tool_mapping,
        "semantic_model_loaded": runner.risk_engine.semantic_pipeline is not None,
        "gin_model_loaded": runner.risk_engine.gin_inference is not None,
    }
