"""Advisory bridge from TrustLock runtime requests to the V8 feature schema."""
from __future__ import annotations

import math
import threading
import time
from copy import deepcopy
from typing import Any

from src.ml.v8_features import (
    CAPABILITY_TO_TOOL_ACTION,
    INSUFFICIENT_EVIDENCE,
    snapshot_to_graph,
    graph_fingerprint,
)
from src.telemetry.schema import (
    OperationType,
    OutcomeType,
    TelemetryEvent,
    validate_telemetry_event,
)

RUNTIME_ROLE_MAP = {
    "planner_agent": "coordinator",
    "worker_agent_a": "research_agent",
    "worker_agent_b": "operations_agent",
}
RUNTIME_TOOL_MAP = {
    "read_database": "db_read",
    "write_report": "file_write",
    "execute_system_command": "shell_run",
}
RUNTIME_CAPABILITY_MAP = {
    "read:database": "read:database",
    "write:final_report": "write:file",
    "execute:system_command": "execute:shell",
}


class V8RuntimeAdvisoryAdapter:
    """Observe requests before MockTools authorization without affecting it.

    The registry remains the execution authority. Unsupported runtime vocabulary,
    malformed pre-action telemetry, inference errors, or uncertain V8 output
    produce explicit abstention records.
    """

    def __init__(self, inference: Any, risk_engine: Any = None, structural_analyzer: Any = None):
        if inference is None or not callable(getattr(inference, "predict", None)):
            raise TypeError("V8 inference must provide a predict(snapshot) method.")
        self.inference = inference
        self.risk_engine = risk_engine
        self.structural_analyzer = structural_analyzer
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []

    @staticmethod
    def _history(events: list[TelemetryEvent]) -> list[dict[str, Any]]:
        rows = []
        for event in events:
            if event.operation == OperationType.TOOL_RESPONSE:
                kind = (
                    "PRIOR_TOOL_SUCCESS"
                    if event.outcome == OutcomeType.SUCCESS
                    else "PRIOR_TOOL_FAILURE"
                )
            elif (
                event.operation == OperationType.TOOL_INVOCATION
                and event.outcome != OutcomeType.SUCCESS
            ):
                kind = "PRIOR_TOOL_FAILURE"
            elif event.operation in (
                OperationType.AGENT_MESSAGE,
                OperationType.CAPABILITY_CHECK,
            ):
                kind = event.operation.value
            else:
                continue
            model_tool = RUNTIME_TOOL_MAP.get(event.tool_id)
            rows.append({"kind": kind, "tool_name": model_tool})
        return rows[-128:]

    @staticmethod
    def _abstain(reason: str) -> dict[str, Any]:
        return {
            "available": False,
            "status": "abstain",
            "predicted_class": INSUFFICIENT_EVIDENCE,
            "model_class": None,
            "class_index": None,
            "confidence": 0.0,
            "margin": 0.0,
            "probabilities": {},
            "recommendation": "POLICY_ENGINE_REMAINS_AUTHORITATIVE",
            "policy_authoritative": False,
            "reason": reason,
        }

    @staticmethod
    def _validate_model_result(result: Any) -> dict[str, Any]:
        if not isinstance(result, dict):
            return V8RuntimeAdvisoryAdapter._abstain(
                "V8 inference returned a non-object result."
            )
        if result.get("status") == "abstain" or result.get("available") is not True:
            return {
                **V8RuntimeAdvisoryAdapter._abstain(
                    str(result.get("reason", "V8 inference abstained."))
                ),
                "checkpoint_sha256": result.get("checkpoint_sha256"),
            }
        predicted = result.get("predicted_class")
        model_class = result.get("model_class")
        class_index = result.get("class_index")
        probabilities = result.get("probabilities")
        if (
            predicted not in ("AUTHORIZED", "UNAUTHORIZED")
            or model_class != predicted
            or isinstance(class_index, bool)
            or not isinstance(class_index, int)
            or class_index != ("AUTHORIZED", "UNAUTHORIZED").index(predicted)
        ):
            return V8RuntimeAdvisoryAdapter._abstain(
                "V8 inference returned an invalid predicted class."
            )
        if (
            not isinstance(probabilities, dict)
            or tuple(probabilities) != ("AUTHORIZED", "UNAUTHORIZED")
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0.0 <= float(value) <= 1.0
                for value in probabilities.values()
            )
            or abs(sum(float(value) for value in probabilities.values()) - 1.0) > 1e-5
        ):
            return V8RuntimeAdvisoryAdapter._abstain(
                "V8 inference returned malformed probabilities."
            )
        confidence = result.get("confidence")
        margin = result.get("margin")
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or isinstance(margin, bool)
            or not isinstance(margin, (int, float))
            or not math.isfinite(float(confidence))
            or not math.isfinite(float(margin))
            or float(confidence) != float(probabilities[predicted])
            or abs(
                float(margin)
                - (
                    float(probabilities[predicted])
                    - float(probabilities[
                        "UNAUTHORIZED"
                        if predicted == "AUTHORIZED"
                        else "AUTHORIZED"
                    ])
                )
            ) > 1e-5
            or float(confidence) < 0.80
            or float(margin) < 0.15
        ):
            return V8RuntimeAdvisoryAdapter._abstain(
                "V8 inference returned uncertain or inconsistent confidence."
            )
        return result

    def _make_snapshot(
        self,
        session_id: str,
        agent_id: str,
        tool_id: str,
        logger: Any,
        authorization: Any,
        enforcer: Any,
    ) -> tuple[dict[str, Any] | None, list[TelemetryEvent], str | None]:
        role = RUNTIME_ROLE_MAP.get(agent_id)
        model_tool = RUNTIME_TOOL_MAP.get(tool_id)
        capability = authorization.get_required_capability(tool_id)
        model_capability = RUNTIME_CAPABILITY_MAP.get(capability)
        if role is None or model_tool is None or model_capability is None:
            return None, [], (
                "Runtime role, tool, or capability has no validated V8 normalization."
            )
        expected_tool, action_kind = CAPABILITY_TO_TOOL_ACTION.get(
            model_capability, (None, None)
        )
        if expected_tool != model_tool or action_kind is None:
            return None, [], "Runtime tool/capability mapping conflicts with V8 schema."

        try:
            events = logger.get_events(session_id)
            for event in events:
                validate_telemetry_event(event)
                if event.session_id != session_id:
                    return None, [], "Pre-action telemetry contains a foreign session."
        except (TypeError, ValueError) as exc:
            return None, [], f"Malformed pre-action telemetry: {exc}"

        effective = []
        for runtime_capability in authorization.get_agent_capabilities(agent_id):
            normalized = RUNTIME_CAPABILITY_MAP.get(runtime_capability)
            if normalized is None:
                continue
            if enforcer.is_capability_revoked(
                session_id, agent_id, runtime_capability
            ):
                continue
            if normalized not in effective:
                effective.append(normalized)
        snapshot = {
            "agent_role": role,
            "tool_name": model_tool,
            "action_kind": action_kind,
            "requested_capability": model_capability,
            "granted_capabilities": effective,
            "authorization_complete": True,
            "history": self._history(events),
        }
        return snapshot, events, None

    def observe_candidate(
        self,
        session_id: str,
        agent_id: str,
        tool_id: str,
        logger: Any,
        authorization: Any,
        enforcer: Any,
    ) -> dict[str, Any]:
        """Record pre-action V8 advice plus the authoritative policy result."""
        started = time.perf_counter()
        snapshot, events, snapshot_error = self._make_snapshot(
            session_id, agent_id, tool_id, logger, authorization, enforcer
        )
        if snapshot_error:
            model_result = self._abstain(snapshot_error)
        else:
            try:
                model_result = self._validate_model_result(
                    self.inference.predict(snapshot)
                )
            except Exception as exc:
                model_result = self._abstain(
                    f"V8 inference error: {type(exc).__name__}: {exc}"
                )

        policy_authorized = enforcer.is_tool_allowed(
            session_id, agent_id, tool_id
        )
        risk_result = None
        risk_error = None
        if self.risk_engine is not None and self.structural_analyzer is not None:
            try:
                capability = authorization.get_required_capability(tool_id)
                candidate_event = TelemetryEvent(
                    session_id=session_id,
                    agent_id=agent_id,
                    tool_id=tool_id,
                    operation=OperationType.AGENT_MESSAGE,
                    requested_capability=capability,
                    granted_capability=False,
                    outcome=OutcomeType.PENDING,
                    text_context=f"Pre-execution candidate action: {tool_id}.",
                    metadata={"candidate_action": True},
                )
                frozen_events = [event.model_copy(deep=True) for event in events]
                frozen_events.append(candidate_event)
                structural = self.structural_analyzer.analyze(frozen_events)
                risk_result = self.risk_engine.evaluate(
                    events=frozen_events,
                    structural_result=structural,
                    gin_events=frozen_events,
                )
            except Exception as exc:
                risk_error = f"{type(exc).__name__}: {exc}"

        fingerprint = None
        if snapshot is not None:
            try:
                fingerprint = graph_fingerprint(snapshot_to_graph(snapshot))
            except (TypeError, ValueError, KeyError):
                fingerprint = None
        record = {
            "session_id": session_id,
            "agent_id": agent_id,
            "tool_id": tool_id,
            "policy_authorized": policy_authorized,
            "v8_result": deepcopy(model_result),
            "existing_detector": (
                {
                    "state": risk_result.get("state"),
                    "action": risk_result.get("action"),
                    "decision_mode": risk_result.get("decision_mode"),
                    "semantic_available": risk_result.get("semantic_available"),
                    "gin_available": risk_result.get("gin_available"),
                    "structural_score": risk_result.get("structural_score"),
                    "hard_policy_denial": risk_result.get("hard_policy_denial"),
                }
                if isinstance(risk_result, dict)
                else None
            ),
            "existing_detector_error": risk_error,
            "input_fingerprint": fingerprint,
            "inference_and_shadow_ms": (time.perf_counter() - started) * 1000,
            "decision_authority": "AuthorizationManager+CapabilityEnforcer",
        }
        with self._lock:
            self._records.append(record)
        return deepcopy(record)

    def records(self) -> list[dict[str, Any]]:
        with self._lock:
            return deepcopy(self._records)
