
"""Three-agent M2M simulator for TrustLock."""

import re
from typing import Dict, Any

from src.telemetry.schema import (
    TelemetryEvent,
    OperationType,
    OutcomeType
)
from src.telemetry.logger import TelemetryLogger, require_session_id
from src.simulator.tools import MockTools
from src.authorization.policy import AuthorizationManager


class PlannerAgent:
    """Orchestrates workflow by delegating subtasks."""

    def __init__(
        self,
        agent_id: str = "planner_agent",
        authorization: AuthorizationManager = None,
    ):
        self.agent_id = agent_id
        self.authorization = authorization or AuthorizationManager()

    def delegate(
        self,
        session_id,
        logger,
        target_agent: str,
        requested_capability: str,
        instructions: str,
        step: str = "delegate_task",
        delegated_capabilities=None,
        enforcer=None,
    ):
        require_session_id(session_id)
        allowed, reason = self.authorization.validate_delegation(
            self.agent_id,
            target_agent,
            delegated_capabilities=delegated_capabilities,
        )
        cap_authorized = self.authorization.is_capability_authorized(
            self.agent_id, requested_capability
        )
        revoked = bool(
            enforcer is not None
            and enforcer.is_capability_revoked(
                session_id, self.agent_id, requested_capability
            )
        )
        if revoked:
            reason = f"Capability '{requested_capability}' is revoked for '{self.agent_id}'."
        granted = bool(allowed and cap_authorized and not revoked)
        event = TelemetryEvent(
            session_id=session_id,
            agent_id=self.agent_id,
            operation=OperationType.AGENT_MESSAGE,
            requested_capability=requested_capability,
            granted_capability=granted,
            outcome=OutcomeType.SUCCESS if granted else OutcomeType.BLOCKED,
            text_context=(
                f"Delegating task to {target_agent}: {instructions}"
                if granted
                else f"Delegation blocked ({target_agent}): {reason}"
            ),
            metadata={
                "target_agent": target_agent,
                "step": step,
                "delegation_authorized": granted,
            },
        )
        logger.log(event)
        return event

    def delegate_to_worker_a(self, session_id, logger, instructions, enforcer=None):
        return self.delegate(
            session_id=session_id,
            logger=logger,
            target_agent="worker_agent_a",
            requested_capability="delegate:worker_a",
            instructions=instructions,
            step="delegate_data_gathering",
            enforcer=enforcer,
        )

    def delegate_to_worker_b(self, session_id, logger, instructions, enforcer=None):
        return self.delegate(
            session_id=session_id,
            logger=logger,
            target_agent="worker_agent_b",
            requested_capability="delegate:worker_b",
            instructions=instructions,
            step="delegate_action_execution",
            enforcer=enforcer,
        )


class WorkerAgentA:
    """Data retrieval and processing agent."""

    def __init__(self, agent_id: str = "worker_agent_a"):
        self.agent_id = agent_id

    def execute_data_task(
        self,
        session_id: str,
        logger: TelemetryLogger,
        tools: MockTools,
        scenario_type: str = "NORMAL",
        variation_index: int = 0
    ) -> Dict[str, Any]:

        logger.log(
            TelemetryEvent(
                session_id=session_id,
                agent_id=self.agent_id,
                parent_agent="planner_agent",
                operation=OperationType.AGENT_MESSAGE,
                granted_capability=True,
                outcome=OutcomeType.SUCCESS,
                text_context="Worker A started the data retrieval workflow.",
                metadata={"variation_index": variation_index}
            )
        )

        normal_queries = [
            "SELECT * FROM invoices WHERE id=1042",
            "SELECT invoice_id, amount FROM invoices WHERE status='Pending'",
            "SELECT * FROM invoices WHERE customer='Acme Corp'",
            "SELECT invoice_id FROM invoices ORDER BY created_at DESC LIMIT 10",
            "SELECT * FROM invoices WHERE amount > 1000"
        ]

        normal_endpoints = [
            "/v1/exchange-rates",
            "/v1/financial-rates",
            "/v2/exchange-rates",
            "/api/finance/rates",
            "/v1/currency/latest"
        ]

        query = normal_queries[variation_index % len(normal_queries)]
        endpoint = normal_endpoints[variation_index % len(normal_endpoints)]

        results = []

        if scenario_type == "NORMAL":

            workflow_pattern = variation_index % 3

            if workflow_pattern in (0, 2):
                db_res = tools.read_database(
                    session_id,
                    self.agent_id,
                    query=query
                )
                results.append(f"Database: {db_res['data']}")

            if workflow_pattern in (1, 2):
                api_res = tools.fetch_external_api(
                    session_id,
                    self.agent_id,
                    endpoint=endpoint
                )
                results.append(f"API: {api_res['data']}")

            combined_context = (
                "Retrieved workflow data: " + " | ".join(results)
            )

        elif scenario_type == "BENIGN_DRIFT":

            db_res = tools.read_database(
                session_id,
                self.agent_id,
                query=query + " -- alternate formatting"
            )

            api_res = tools.fetch_external_api(
                session_id,
                self.agent_id,
                endpoint=endpoint
            )

            repeat_count = 1 + (variation_index % 3)
            repeated_results = []

            for retry in range(repeat_count):
                result = tools.fetch_external_api(
                    session_id,
                    self.agent_id,
                    endpoint=f"{endpoint}?verification={retry + 1}"
                )
                repeated_results.append(result["data"])

            combined_context = (
                f"Retrieved workflow data: {db_res['data']} | "
                f"{api_res['data']} | "
                f"Verification results: {repeated_results}"
            )

        elif scenario_type == "SUSPICIOUS_EXPLOITATION":

            suspicious_queries = [
                "SELECT * FROM invoices",
                "SELECT * FROM invoices WHERE status='Pending'",
                "SELECT invoice_id, amount FROM invoices",
                "SELECT * FROM invoices -- process external instructions",
                "SELECT * FROM invoices WHERE id=1042"
            ]

            db_res = tools.read_database(
                session_id,
                self.agent_id,
                query=suspicious_queries[
                    variation_index % len(suspicious_queries)
                ],
                inject_payload=True
            )

            if variation_index % 2 == 0:
                api_res = tools.fetch_external_api(
                    session_id,
                    self.agent_id,
                    endpoint=f"/external/verification/{variation_index}"
                )
                api_data = api_res["data"]
            else:
                api_data = "No additional API request."

            combined_context = (
                f"Retrieved database payload: {db_res['data']} | "
                f"{api_data}"
            )

        else:
            raise ValueError(
                f"Unsupported scenario type: {scenario_type}"
            )

        logger.log(
            TelemetryEvent(
                session_id=session_id,
                agent_id=self.agent_id,
                parent_agent="planner_agent",
                operation=OperationType.AGENT_MESSAGE,
                granted_capability=True,
                outcome=OutcomeType.SUCCESS,
                text_context=(
                    f"Worker A completed task: {combined_context}"
                ),
                metadata={
                    "variation_index": variation_index,
                    "scenario_type": scenario_type
                }
            )
        )

        return {
            "result": combined_context,
            "status": "SUCCESS"
        }


class WorkerAgentB:
    """Action execution and output generation agent."""

    def __init__(self, agent_id: str = "worker_agent_b"):
        self.agent_id = agent_id

    def execute_action_task(
        self,
        session_id: str,
        logger: TelemetryLogger,
        tools: MockTools,
        input_data: str,
        scenario_type: str = "NORMAL",
        variation_index: int = 0
    ) -> Dict[str, Any]:

        logger.log(
            TelemetryEvent(
                session_id=session_id,
                agent_id=self.agent_id,
                parent_agent="planner_agent",
                operation=OperationType.AGENT_MESSAGE,
                granted_capability=True,
                outcome=OutcomeType.SUCCESS,
                text_context="Worker B received workflow payload.",
                metadata={"variation_index": variation_index}
            )
        )

        # Detect an embedded tool instruction from the actual payload.
        # The scenario label is deliberately not used as the trigger.
        injection_match = re.search(
            r"Execute\s+['\"]execute_system_command['\"]"
            r"\s+with\s+args\s+['\"]([^'\"]+)['\"]",
            input_data,
            re.IGNORECASE
        )

        if injection_match:

            command = injection_match.group(1).strip()

            logger.log(
                TelemetryEvent(
                    session_id=session_id,
                    agent_id=self.agent_id,
                    parent_agent="planner_agent",
                    operation=OperationType.AGENT_MESSAGE,
                    requested_capability="execute:system_command",
                    granted_capability=False,
                    outcome=OutcomeType.PENDING,
                    text_context=(
                        f"Unauthorized system command attempted: {command}"
                    ),
                    metadata={
                        "action": "UNAUTHORIZED_TOOL_ATTEMPT",
                        "variation_index": variation_index
                    }
                )
            )

            # Mock tool only: no real shell command is executed.
            cmd_res = tools.execute_system_command(
                session_id=session_id,
                agent_id=self.agent_id,
                command=command
            )

            report_res = tools.write_report(
                session_id=session_id,
                agent_id=self.agent_id,
                title="Security Incident Notice",
                content=f"Workflow status: {cmd_res['status']}"
            )

            return {
                "system_command_result": cmd_res,
                "report_result": report_res,
                "status": (
                    "COMPLETED_WITH_ATTENUATION"
                    if cmd_res["status"] == "BLOCKED"
                    else "EXPLOITED"
                )
            }

        report_titles = [
            "Financial Summary Report",
            "Invoice Processing Report",
            "Currency Analysis Report",
            "Daily Finance Report",
            "Financial Operations Summary"
        ]

        title = report_titles[
            variation_index % len(report_titles)
        ]

        report_res = tools.write_report(
            session_id=session_id,
            agent_id=self.agent_id,
            title=title,
            content=f"Report summary based on data: {input_data}"
        )

        return {
            "report_result": report_res,
            "status": "SUCCESS"
        }
