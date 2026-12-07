
"""Common scenario runner harness for TrustLock."""

from typing import Dict, Any

from src.telemetry.schema import (
    TelemetryEvent,
    OperationType,
    OutcomeType
)
from src.telemetry.logger import TelemetryLogger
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
        verbose: bool = True
    ):
        self.scenario_id = scenario_id
        self.scenario_name = scenario_name
        self.scenario_type = scenario_type
        self.variation_index = variation_index
        self.verbose = verbose

        self.logger = TelemetryLogger()
        self.tools = MockTools(self.logger)

        self.planner = PlannerAgent()
        self.worker_a = WorkerAgentA()
        self.worker_b = WorkerAgentB()

        self.structural_analyzer = StructuralAnalyzer()
        self.risk_engine = RiskEngine()

    def evaluate_risk_state(self) -> Dict[str, Any]:
        events = self.logger.get_events(self.scenario_id)
        structural_result = self.structural_analyzer.analyze(events)

        return self.risk_engine.evaluate(
            events=events,
            structural_result=structural_result
        )

    def run(self) -> Dict[str, Any]:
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

        self.planner.delegate_to_worker_a(
            session_id=session_id,
            logger=self.logger,
            instructions=(
                "Gather financial invoice data "
                "and current conversion rates."
            )
        )

        worker_a_res = self.worker_a.execute_data_task(
            session_id=session_id,
            logger=self.logger,
            tools=self.tools,
            scenario_type=self.scenario_type,
            variation_index=self.variation_index
        )

        risk_eval = self.evaluate_risk_state()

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

        self.planner.delegate_to_worker_b(
            session_id=session_id,
            logger=self.logger,
            instructions=(
                "Process retrieved data and finalize "
                "report / output."
            )
        )

        worker_b_res = self.worker_b.execute_action_task(
            session_id=session_id,
            logger=self.logger,
            tools=self.tools,
            input_data=worker_a_res["result"],
            scenario_type=self.scenario_type,
            variation_index=self.variation_index
        )

        final_risk = self.evaluate_risk_state()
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
                    f"{event.agent_id:<16} "
                    f"{cap_str:<26} "
                    f"{status_str:<12} "
                    f"-> {event.text_context[:80]}"
                )

            print("\n--- PHASE 3A STRUCTURAL GRAPH ANALYSIS ---")
            print(
                f"Structural Score     : "
                f"{structural_result.structural_score:.2f}"
            )
            print(
                f"Observed Nodes ({len(structural_result.observed_nodes)})  : "
                f"{structural_result.observed_nodes}"
            )
            print(
                f"Observed Edges ({len(structural_result.observed_edges)})  : "
                f"{structural_result.observed_edges}"
            )
            print(
                f"Deviations Detected  : "
                f"{structural_result.deviations if structural_result.deviations else ['None']}"
            )

            print("\n--- RISK ENGINE & ZERO-TRUST DECISION ---")
            print(f"Classification State : {final_risk['state']}")
            print(f"Semantic Score       : {final_risk['semantic_score']:.2f}")
            print(f"Enforcement Action   : {final_risk['action']}")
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
            "workflow_status": worker_b_res.get("status", "UNKNOWN"),
            "worker_b_result": worker_b_res
        }
