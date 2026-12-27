"""Authorization and enforcement regression tests using mock tools only."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from src.telemetry.logger import TelemetryLogger
from src.simulator.tools import MockTools
from src.scenarios.runner import ScenarioRunner
from src.telemetry.schema import TelemetryEvent, OperationType, OutcomeType
from src.analyzer.structural import StructuralAnalyzer


class AuthorizationRegressionTests(unittest.TestCase):
    def setUp(self):
        self.logger = TelemetryLogger()
        self.tools = MockTools(self.logger)
        self.session = "authorization-regression"

    def test_tc01_authorized_operations_are_allowed(self):
        read = self.tools.read_database(
            self.session, "worker_agent_a", "SELECT invoice_id FROM invoices"
        )
        report = self.tools.write_report(
            self.session, "worker_agent_b", "Test report", "Safe content"
        )
        self.assertEqual(read["status"], "SUCCESS")
        self.assertEqual(report["status"], "SUCCESS")

    def test_unauthorized_agent_is_blocked_before_command_execution(self):
        # Worker A is not granted execute:system_command in capabilities.json.
        before = len(self.logger.get_events(self.session))
        result = self.tools.execute_system_command(
            self.session, "worker_agent_a", "SIMULATED harmless command"
        )
        self.assertEqual(result["status"], "BLOCKED")
        new_events = self.logger.get_events(self.session)[before:]
        self.assertTrue(new_events)
        self.assertTrue(all(event.outcome == OutcomeType.BLOCKED for event in new_events))
        self.assertFalse(any(
            event.operation == OperationType.TOOL_RESPONSE
            for event in new_events
        ))

    def test_unknown_agent_and_unknown_tool_fail_closed(self):
        self.assertFalse(
            self.tools.authorization.is_authorized(
                "unknown_agent", "execute_system_command"
            )
        )
        self.assertFalse(
            self.tools.authorization.is_authorized(
                "worker_agent_b", "unregistered_tool"
            )
        )
        self.assertIsNone(
            self.tools.authorization.get_required_capability(
                "unregistered_tool"
            )
        )

    def test_revoked_command_has_no_success_or_response_telemetry(self):
        self.tools.revoke_capability(
            self.session, "worker_agent_b", "execute:system_command"
        )
        before = len(self.logger.get_events(self.session))
        result = self.tools.execute_system_command(
            self.session, "worker_agent_b", "SIMULATED harmless command"
        )
        self.assertEqual(result["status"], "BLOCKED")
        events = self.logger.get_events(self.session)[before:]
        self.assertTrue(events)
        self.assertTrue(all(event.outcome == OutcomeType.BLOCKED for event in events))
        self.assertFalse(any(
            event.operation == OperationType.TOOL_RESPONSE
            for event in events
        ))

    def test_tc03_and_tc04_revoked_command_is_blocked_repeatedly(self):
        self.tools.revoke_capability(
            self.session, "worker_agent_b", "execute:system_command"
        )
        for _ in range(4):
            result = self.tools.execute_system_command(
                self.session, "worker_agent_b", "SIMULATED harmless command"
            )
            self.assertEqual(result["status"], "BLOCKED")

    def test_tc05_unrelated_authorized_report_remains_available(self):
        self.tools.revoke_capability(
            self.session, "worker_agent_b", "execute:system_command"
        )
        result = self.tools.write_report(
            self.session, "worker_agent_b", "Incident report", "Command blocked"
        )
        self.assertEqual(result["status"], "SUCCESS")

    def test_revocation_is_session_scoped(self):
        self.tools.revoke_capability(
            self.session, "worker_agent_b", "execute:system_command"
        )
        blocked = self.tools.execute_system_command(
            self.session, "worker_agent_b", "SIMULATED command"
        )
        other_session = self.tools.execute_system_command(
            "different-session", "worker_agent_b", "SIMULATED command"
        )
        self.assertEqual(blocked["status"], "BLOCKED")
        self.assertEqual(other_session["status"], "SUCCESS")

    def test_unknown_agent_cannot_invoke_registered_tool(self):
        result = self.tools.execute_system_command(
            self.session, "unknown_agent", "SIMULATED command"
        )
        self.assertEqual(result["status"], "BLOCKED")
        self.assertIsNone(result["output"] if "output" in result else None)

    def test_tc09_concurrent_calls_cannot_bypass_revocation(self):
        self.tools.revoke_capability(
            self.session, "worker_agent_b", "execute:system_command"
        )
        def attempt(_):
            return self.tools.execute_system_command(
                self.session, "worker_agent_b", "SIMULATED harmless command"
            )["status"]
        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(attempt, range(32)))
        self.assertEqual(results.count("SUCCESS"), 0)
        self.assertEqual(results.count("BLOCKED"), 32)

    def test_tc10_authorized_capability_can_be_restored(self):
        self.tools.revoke_capability(
            self.session, "worker_agent_b", "execute:system_command"
        )
        restored = self.tools.restore_capability(
            self.session, "worker_agent_b", "execute:system_command"
        )
        self.assertTrue(restored)
        result = self.tools.execute_system_command(
            self.session, "worker_agent_b", "SIMULATED harmless command"
        )
        self.assertEqual(result["status"], "SUCCESS")

    def test_unauthorized_agent_cannot_restore_capability(self):
        self.tools.revoke_capability(
            self.session, "worker_agent_a", "execute:system_command"
        )
        restored = self.tools.restore_capability(
            self.session, "worker_agent_a", "execute:system_command"
        )
        self.assertFalse(restored)

    def test_tc02_repeated_api_activity_is_structural_drift_evidence(self):
        events = []
        for index in range(3):
            events.append(TelemetryEvent(
                session_id=self.session, agent_id="worker_agent_a",
                tool_id="fetch_external_api",
                operation=OperationType.TOOL_INVOCATION,
                requested_capability="query:api",
                granted_capability=True, outcome=OutcomeType.SUCCESS,
                text_context=f"API request {index}",
            ))
        result = StructuralAnalyzer().analyze(events)
        self.assertGreater(result.structural_score, 0.0)

    def test_tc06_risk_evaluation_exception_activates_fail_safe(self):
        runner = ScenarioRunner(
            scenario_id="fail-safe-test", scenario_name="Fail-safe test",
            scenario_type="NORMAL", verbose=False,
        )
        def fail_analysis(_events):
            raise RuntimeError("Injected test failure")
        runner.structural_analyzer.analyze = fail_analysis
        result = runner.safe_evaluate_risk_state()
        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")
        self.assertTrue(runner.tools.is_capability_revoked(
            "fail-safe-test", "worker_agent_b", "execute:system_command"
        ))


if __name__ == "__main__":
    unittest.main()
