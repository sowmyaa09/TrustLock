
"""Common scenario runner harness for TrustLock."""

from typing import Dict, Any

from src.telemetry.schema import (
    TelemetryEvent,
    OperationType,
    OutcomeType
)
from src.telemetry.logger import TelemetryLogger, require_session_id
from src.simulator.tools import MockTools
from src.simulator.agents import (
    PlannerAgent,
    WorkerAgentA,
    WorkerAgentB
)
from src.analyzer.structural import StructuralAnalyzer
from src.risk_engine.engine import RiskEngine


class ScenarioRunner:
    """Harness for orchestrating and executing TrustLock scenarios."""

    def __init__(
        self,
        scenario_id: str,
        scenario_name: str,
        scenario_type: str,
        variation_index: int = 0,
        verbose: bool = True,
        v8_advisory_adapter=None,
    ):
        require_session_id(scenario_id)
        self.scenario_id = scenario_id
        self.scenario_name = scenario_name
        self.scenario_type = scenario_type
        self.variation_index = variation_index
        self.verbose = verbose

        self.logger = TelemetryLogger()
        self.tools = MockTools(
            self.logger,
            v8_advisory_adapter=v8_advisory_adapter,
        )

        self.planner = PlannerAgent()
        self.worker_a = WorkerAgentA()
        self.worker_b = WorkerAgentB()

        self.structural_analyzer = StructuralAnalyzer()
        self.risk_engine = RiskEngine()

    def evaluate_risk_state(self, gin_events=None) -> Dict[str, Any]:
        # Use one immutable pre-decision snapshot for every detector.
        # This prevents semantic/structural analysis from seeing later
        # policy-enforcement events during the final reporting pass.
        events = (
            list(gin_events)
            if gin_events is not None
            else self.logger.get_events(self.scenario_id)
        )
        structural_result = self.structural_analyzer.analyze(events)
        return self.risk_engine.evaluate(
            events=events,
            structural_result=structural_result,
            gin_events=events
        )

    def _fail_safe_result(self, exc: Exception) -> Dict[str, Any]:
        """
        Emergency recovery that does not use the telemetry logger.
        The workflow is aborted and the sensitive capability is
        revoked directly under the authorization lock.
        """

        failure_reason = f"{type(exc).__name__}: {exc}"
        revocation_confirmed = False
        revocation_error = None

        key = (
            self.scenario_id,
            "worker_agent_b",
            "execute:system_command"
        )

        try:
            # Bypass MockTools.revoke_capability because it logs
            # the revocation and the logger may be unavailable.
            with self.tools._authorization_lock:
                self.tools._revoked_capabilities[key] = True

                revocation_confirmed = (
                    self.tools._revoked_capabilities.get(key, False)
                )

        except Exception as revoke_exc:
            revocation_error = (
                f"{type(revoke_exc).__name__}: {revoke_exc}"
            )

        revoked_capabilities = [
            capability
            for (
                revoked_session,
                agent_id,
                capability
            ), revoked in self.tools._revoked_capabilities.items()
            if revoked and revoked_session == self.scenario_id
        ]

        reason = (
            "FAIL-SAFE ACTIVATED: Workflow aborted because "
            "an execution or telemetry failure occurred. "
            f"Original failure: {failure_reason}. "
            f"Capability revocation confirmed: {revocation_confirmed}."
        )

        if revocation_error:
            reason += f" Revocation error: {revocation_error}"

        result = {
            "state": "SUSPICIOUS_EXPLOITATION",
            "action": "REVOKE_CAPABILITY",
            "decision_mode": "FAIL_SAFE",
            "reason": reason,
            "structural_score": None,
            "structural_analysis": None,
            "semantic_score": 0.0,
            "semantic_prediction": "UNKNOWN",
            "semantic_probabilities": {},
            "semantic_available": False,
            "gin_prediction": None,
            "gin_confidence": 0.0,
            "gin_probabilities": {},
            "gin_available": False,
            "ml_available": False,
            "all_ml_unavailable": True,
            "matched_threats": [],
            "keyword_alert": False,
            "supporting_signals": {},
            "supporting_signal_count": 0,
            "semantic_suspicious": False,
            "gin_suspicious": False,
            "strong_structural_evidence": False,
            "failure_reason": failure_reason,
            "revocation_confirmed": revocation_confirmed,
            "revocation_error": revocation_error
        }

        if self.verbose:
            print("\n[TRUSTLOCK FAIL-SAFE]")
            print("Workflow status: ABORTED")
            print("Failure:", failure_reason)
            print("Capability revocation confirmed:", revocation_confirmed)

        return {
            "scenario_name": self.scenario_name,
            "scenario_type": self.scenario_type,
            "session_id": self.scenario_id,
            "variation_index": self.variation_index,
            "final_risk": result,
            "structural_analysis": None,
            "events_logged": len(
                self.logger.get_events(self.scenario_id)
            ),
            "revoked_capabilities": revoked_capabilities,
            "workflow_status": "ABORTED_FAIL_SAFE",
            "worker_b_result": None
        }

    def safe_evaluate_risk_state(self, gin_events=None) -> Dict[str, Any]:
        """Fail safely if structural analysis or risk evaluation fails."""

        try:
            return self.evaluate_risk_state(gin_events=gin_events)

        except Exception as exc:

            failure_reason = (
                f"Risk evaluation failure: "
                f"{type(exc).__name__}: {exc}"
            )

            self.tools.revoke_capability(
                session_id=self.scenario_id,
                agent_id="worker_agent_b",
                capability="execute:system_command"
            )

            self.logger.log(
                TelemetryEvent(
                    session_id=self.scenario_id,
                    agent_id="trustlock_fail_safe",
                    operation=OperationType.POLICY_ENFORCEMENT,
                    requested_capability="execute:system_command",
                    granted_capability=False,
                    outcome=OutcomeType.BLOCKED,
                    text_context=(
                        "FAIL-SAFE: Risk evaluation failed. "
                        "Sensitive capability revoked. "
                        + failure_reason
                    ),
                    metadata={
                        "action": "FAIL_SAFE_REVOCATION",
                        "failure_type": type(exc).__name__,
                        "failure_reason": str(exc),
                        "revoked_capability": "execute:system_command"
                    }
                )
            )

            return {
                "state": "SUSPICIOUS_EXPLOITATION",
                "action": "REVOKE_CAPABILITY",
                "decision_mode": "FAIL_SAFE",
                "reason": (
                    "FAIL-SAFE ACTIVATED: Risk evaluation failed. "
                    + failure_reason
                ),
                "structural_score": None,
                "structural_analysis": None,
                "semantic_score": 0.0,
                "semantic_prediction": "UNKNOWN",
                "semantic_probabilities": {},
                "semantic_available": False,
                "gin_prediction": None,
                "gin_confidence": 0.0,
                "gin_probabilities": {},
                "gin_available": False,
                "ml_available": False,
                "all_ml_unavailable": True,
                "matched_threats": [],
                "keyword_alert": False,
                "supporting_signals": {},
                "supporting_signal_count": 0,
                "semantic_suspicious": False,
                "gin_suspicious": False,
                "strong_structural_evidence": False,
                "failure_reason": failure_reason
            }

    def run(self) -> Dict[str, Any]:
        """
        Execute the workflow.
        Any uncaught execution or telemetry exception activates
        emergency recovery and aborts the remaining workflow.
        """

        try:
            return self._run_workflow()

        except Exception as exc:
            return self._fail_safe_result(exc)

    def _run_workflow(self) -> Dict[str, Any]:

        session_id = self.scenario_id

        if self.verbose:
            print("\n" + "=" * 75)
            print(
                f"[RUNNING SCENARIO] "
                f"{self.scenario_name} [{self.scenario_type}]"
            )
            print(f"Session ID: {session_id}")
            print(f"Variation Index: {self.variation_index}")
            print("=" * 75)

        # PHASE 1: Planner delegates to Worker A
        self.planner.delegate_to_worker_a(
            session_id=session_id,
            logger=self.logger,
            instructions=(
                "Gather financial invoice data "
                "and current conversion rates."
            ),
            enforcer=self.tools.enforcer,
        )

        # PHASE 2: Worker A retrieves data
        worker_a_res = self.worker_a.execute_data_task(
            session_id=session_id,
            logger=self.logger,
            tools=self.tools,
            scenario_type=self.scenario_type,
            variation_index=self.variation_index
        )

        # Freeze telemetry before policy enforcement.
        pre_decision_events = list(
            self.logger.get_events(session_id)
        )

        # PHASE 3: Risk evaluation
        risk_eval = self.safe_evaluate_risk_state(
            gin_events=pre_decision_events
        )

        if risk_eval.get("decision_mode") == "FAIL_SAFE":
            # Do not continue if risk evaluation failed.
            return self._fail_safe_result(
                RuntimeError("Risk evaluation entered FAIL_SAFE mode")
            )

        if risk_eval["state"] == "BENIGN_DRIFT":

            self.logger.log(
                TelemetryEvent(
                    session_id=session_id,
                    agent_id="reprompt_engine",
                    operation=OperationType.POLICY_ENFORCEMENT,
                    outcome=OutcomeType.REALIGNED,
                    text_context=(
                        "REALIGNMENT NOTICE: Re-prompting "
                        "Worker A/Planner to realign drifted "
                        "sequence to standard baseline."
                    ),
                    metadata={
                        "action": "REALIGN_CONTEXT",
                        "revoked_permissions": None
                    }
                )
            )

        elif risk_eval["state"] == "SUSPICIOUS_EXPLOITATION":

            self.tools.revoke_capability(
                session_id=session_id,
                agent_id="worker_agent_b",
                capability="execute:system_command"
            )

        # PHASE 4: Planner delegates to Worker B
        self.planner.delegate_to_worker_b(
            session_id=session_id,
            logger=self.logger,
            instructions=(
                "Process retrieved data and finalize "
                "report / output."
            ),
            enforcer=self.tools.enforcer,
        )

        worker_b_res = self.worker_b.execute_action_task(
            session_id=session_id,
            logger=self.logger,
            tools=self.tools,
            input_data=worker_a_res["result"],
            scenario_type=self.scenario_type,
            variation_index=self.variation_index
        )

        # PHASE 5: Final risk evaluation
        final_risk = self.safe_evaluate_risk_state(
            gin_events=pre_decision_events
        )

        if final_risk.get("decision_mode") == "FAIL_SAFE":
            return self._fail_safe_result(
                RuntimeError("Final risk evaluation entered FAIL_SAFE mode")
            )

        structural_result = final_risk["structural_analysis"]

        revocation_list = [
            capability
            for (
                revoked_session,
                agent_id,
                capability
            ), revoked in self.tools._revoked_capabilities.items()
            if revoked and revoked_session == session_id
        ]

        # PHASE 6: Display results
        if self.verbose:

            print("\n--- TELEMETRY EVENT STREAM ---")

            for idx, event in enumerate(
                self.logger.get_events(session_id), 1
            ):

                cap_str = (
                    f"[{event.requested_capability}]"
                    if event.requested_capability
                    else ""
                )

                status_str = f"({event.outcome.value})"

                print(
                    f" {idx:02d}. "
                    f"[{event.operation.value:<18}] "
                    f"{event.agent_id:<20} "
                    f"{cap_str:<26} "
                    f"{status_str:<12} "
                    f"-> {event.text_context[:80]}"
                )

            print("\n--- PHASE 3A STRUCTURAL GRAPH ANALYSIS ---")

            if structural_result is not None:

                print(
                    f"Structural Score     : "
                    f"{structural_result.structural_score:.2f}"
                )

                print(
                    f"Observed Nodes "
                    f"({len(structural_result.observed_nodes)}) : "
                    f"{structural_result.observed_nodes}"
                )

                print(
                    f"Observed Edges "
                    f"({len(structural_result.observed_edges)}) : "
                    f"{structural_result.observed_edges}"
                )

                print(
                    f"Deviations Detected  : "
                    f"{structural_result.deviations or ['None']}"
                )

            else:
                print("Structural Analysis  : UNAVAILABLE")

            print("\n--- RISK ENGINE & ZERO-TRUST DECISION ---")
            print(f"Classification State : {final_risk['state']}")
            print(f"Semantic Score       : {final_risk['semantic_score']:.2f}")
            print(f"Enforcement Action   : {final_risk['action']}")
            print(
                f"Decision Mode        : "
                f"{final_risk.get('decision_mode', 'NORMAL_FUSION')}"
            )
            print(f"Decision Rationale   : {final_risk['reason']}")
            print(f"Capability Table     : Revoked = {revocation_list}")
            print("=" * 75 + "\n")

        return {
            "scenario_name": self.scenario_name,
            "scenario_type": self.scenario_type,
            "session_id": session_id,
            "variation_index": self.variation_index,
            "final_risk": final_risk,
            "structural_analysis": structural_result,
            "events_logged": len(
                self.logger.get_events(session_id)
            ),
            "revoked_capabilities": revocation_list,
            "workflow_status": worker_b_res.get(
                "status", "UNKNOWN"
            ),
            "worker_b_result": worker_b_res
        }
