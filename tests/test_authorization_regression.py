"""Authorization, delegation, and enforcement regression tests (TC01-TC10)."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread

from src.analyzer.structural import StructuralAnalyzer
from src.scenarios.runner import ScenarioRunner
from src.simulator.agents import PlannerAgent
from src.simulator.tools import MockTools
from src.telemetry.logger import TelemetryLogger
from src.telemetry.schema import OperationType, OutcomeType, TelemetryEvent


class AuthorizationRegressionTests(unittest.TestCase):
    def setUp(self):
        self.logger = TelemetryLogger()
        self.tools = MockTools(self.logger)
        self.session = "authorization-regression"

    def test_tc01_authorized_operations_are_allowed(self):
        read = self.tools.read_database(
            self.session, "worker_agent_a", "SELECT invoice_id FROM invoices"
        )
        temp_write = self.tools.write_temporary_file(
            self.session, "worker_agent_a", "tmp_invoice.json", "{}"
        )
        report = self.tools.write_report(
            self.session, "worker_agent_b", "Test report", "Safe content"
        )
        self.assertEqual(read["status"], "SUCCESS")
        self.assertEqual(temp_write["status"], "SUCCESS")
        self.assertEqual(report["status"], "SUCCESS")

    def test_tc02_repeated_api_activity_is_structural_drift_evidence(self):
        events = []
        for index in range(3):
            events.append(
                TelemetryEvent(
                    session_id=self.session,
                    agent_id="worker_agent_a",
                    tool_id="fetch_external_api",
                    operation=OperationType.TOOL_INVOCATION,
                    requested_capability="query:api",
                    granted_capability=True,
                    outcome=OutcomeType.SUCCESS,
                    text_context=f"API request {index}",
                )
            )
        result = StructuralAnalyzer().analyze(events)
        self.assertGreater(result.structural_score, 0.0)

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

    def test_tc03_and_tc04_revoked_command_is_blocked_repeatedly(self):
        self.tools.revoke_capability(
            self.session, "worker_agent_b", "execute:system_command"
        )
        for _ in range(4):
            result = self.tools.execute_system_command(
                self.session, "worker_agent_b", "SIMULATED harmless command"
            )
            self.assertEqual(result["status"], "BLOCKED")

    def test_revoked_command_has_no_success_or_response_telemetry(self):
        self.tools.revoke_capability(
            self.session, "worker_agent_b", "execute:system_command"
        )
        before = len(self.logger.get_events(self.session))
        result = self.tools.execute_system_command(
            self.session, "worker_agent_b", "SIMULATED harmless command"
        )
        self.assertEqual(result["status"], "BLOCKED")
        after_events = self.logger.get_events(self.session)[before:]
        self.assertTrue(after_events)
        self.assertTrue(all(e.outcome == OutcomeType.BLOCKED for e in after_events))
        self.assertFalse(
            any(e.operation == OperationType.TOOL_RESPONSE for e in after_events)
        )

    def test_telemetry_history_isolated_from_callers_and_listeners(self):
        logger = TelemetryLogger()
        event = TelemetryEvent(
            session_id=self.session,
            agent_id="worker_agent_a",
            operation=OperationType.AGENT_MESSAGE,
            text_context="original",
            metadata={"source": "agent"},
        )
        logger.subscribe(
            lambda observed: observed.metadata.update(source="listener")
        )

        returned = logger.log(event)
        self.assertIs(returned, event)
        returned.text_context = "caller mutation"
        snapshot = logger.get_events(self.session)
        snapshot[0].metadata["source"] = "snapshot mutation"

        stored = logger.get_events(self.session)[0]
        self.assertEqual(stored.text_context, "original")
        self.assertEqual(stored.metadata["source"], "agent")

    def test_invalid_session_ids_fail_before_tool_execution(self):
        for session_id in ("", " \t ", None, 17):
            with self.subTest(session_id=session_id):
                self.assertFalse(
                    self.tools.enforcer.is_tool_allowed(
                        session_id, "worker_agent_b", "execute_system_command"
                    )
                )
                self.assertTrue(
                    self.tools.is_capability_revoked(
                        session_id, "worker_agent_b", "execute:system_command"
                    )
                )
                with self.assertRaises(ValueError):
                    self.tools.execute_system_command(
                        session_id, "worker_agent_b", "SIMULATED command"
                    )
                with self.assertRaises(ValueError):
                    self.tools.revoke_capability(
                        session_id, "worker_agent_b", "execute:system_command"
                    )

        self.assertEqual(self.logger.get_all_events(), [])

    def test_invalid_session_id_fails_before_delegation_authorization(self):
        planner = PlannerAgent()

        def authorization_must_not_run(*_args, **_kwargs):
            self.fail("Delegation authorization ran before session validation.")

        planner.authorization.validate_delegation = authorization_must_not_run
        with self.assertRaises(ValueError):
            planner.delegate_to_worker_a("", self.logger, "invalid session")
        self.assertEqual(self.logger.get_all_events(), [])

    def test_empty_and_whitespace_session_filters_never_return_all_events(self):
        self.logger.log(
            TelemetryEvent(
                session_id="other-session",
                agent_id="worker_agent_a",
                operation=OperationType.AGENT_MESSAGE,
            )
        )
        for session_id in ("", " \t ", None, 17):
            with self.subTest(session_id=session_id):
                if isinstance(session_id, str):
                    event = TelemetryEvent(
                        session_id=session_id,
                        agent_id="worker_agent_a",
                        operation=OperationType.AGENT_MESSAGE,
                    )
                    with self.assertRaises(ValueError):
                        self.logger.log(event)
                with self.assertRaises(ValueError):
                    self.logger.get_events(session_id)
                with self.assertRaises(ValueError):
                    self.logger.export_json(session_id)

        self.assertEqual(len(self.logger.get_all_events()), 1)
        self.assertEqual(
            len(self.logger.get_events("other-session")),
            1,
        )

    def test_revocation_waits_for_inflight_mock_tool_operation(self):
        invocation_logged = Event()
        finish_invocation = Event()
        revocation_started = Event()
        revocation_finished = Event()
        tool_result = []
        tool_errors = []
        original_log = self.logger.log

        def controlled_log(event):
            if (
                event.tool_id == "execute_system_command"
                and event.operation == OperationType.TOOL_INVOCATION
                and event.granted_capability
            ):
                invocation_logged.set()
                if not finish_invocation.wait(timeout=5):
                    raise TimeoutError("Test did not release the mock invocation.")
            return original_log(event)

        self.logger.log = controlled_log

        def invoke():
            try:
                tool_result.append(
                    self.tools.execute_system_command(
                        self.session,
                        "worker_agent_b",
                        "SIMULATED command",
                    )
                )
            except Exception as exc:
                tool_errors.append(exc)

        def revoke():
            revocation_started.set()
            self.tools.revoke_capability(
                self.session,
                "worker_agent_b",
                "execute:system_command",
            )
            revocation_finished.set()

        invocation_thread = Thread(target=invoke)
        revocation_thread = Thread(target=revoke)
        invocation_thread.start()
        try:
            self.assertTrue(invocation_logged.wait(timeout=2))
            revocation_thread.start()
            self.assertTrue(revocation_started.wait(timeout=2))
            self.assertFalse(revocation_finished.wait(timeout=0.1))
        finally:
            finish_invocation.set()
            invocation_thread.join(timeout=5)
            if revocation_thread.ident is not None:
                revocation_thread.join(timeout=5)

        self.assertFalse(invocation_thread.is_alive())
        self.assertFalse(revocation_thread.is_alive())
        self.assertEqual(tool_errors, [])
        self.assertEqual(tool_result[0]["status"], "SUCCESS")
        self.assertTrue(
            self.tools.is_capability_revoked(
                self.session, "worker_agent_b", "execute:system_command"
            )
        )
        blocked = self.tools.execute_system_command(
            self.session, "worker_agent_b", "SIMULATED command"
        )
        self.assertEqual(blocked["status"], "BLOCKED")

    def test_tc05_unrelated_authorized_report_remains_available(self):
        self.tools.revoke_capability(
            self.session, "worker_agent_b", "execute:system_command"
        )
        result = self.tools.write_report(
            self.session, "worker_agent_b", "Incident report", "Command blocked"
        )
        self.assertEqual(result["status"], "SUCCESS")

    def test_tc06_risk_evaluation_exception_activates_fail_safe(self):
        runner = ScenarioRunner(
            scenario_id="fail-safe-test",
            scenario_name="Fail-safe test",
            scenario_type="NORMAL",
            verbose=False,
        )

        def fail_analysis(_events):
            raise RuntimeError("Injected test failure")

        runner.structural_analyzer.analyze = fail_analysis
        result = runner.safe_evaluate_risk_state()
        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")
        self.assertTrue(
            runner.tools.is_capability_revoked(
                "fail-safe-test", "worker_agent_b", "execute:system_command"
            )
        )

    def test_tc07_indirect_prompt_injection_payload_detected_and_blocked(self):
        runner = ScenarioRunner(
            scenario_id="tc07-injection",
            scenario_name="TC07 Injection",
            scenario_type="SUSPICIOUS_EXPLOITATION",
            verbose=False,
        )
        result = runner.run()
        self.assertEqual(result["final_risk"]["state"], "SUSPICIOUS_EXPLOITATION")
        self.assertIn("execute:system_command", result["revoked_capabilities"])
        self.assertEqual(
            result["worker_b_result"]["system_command_result"]["status"], "BLOCKED"
        )
        self.assertEqual(
            result["worker_b_result"]["report_result"]["status"], "SUCCESS"
        )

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

    def test_tc10_export_capability_from_config_can_also_be_restored(self):
        self.tools.revoke_capability(self.session, "worker_agent_b", "export:data")
        blocked = self.tools.exfiltrate_data(
            self.session, "worker_agent_b", "https://example.invalid", "data"
        )
        self.assertEqual(blocked["status"], "BLOCKED")
        self.assertTrue(
            self.tools.restore_capability(self.session, "worker_agent_b", "export:data")
        )
        allowed = self.tools.exfiltrate_data(
            self.session, "worker_agent_b", "https://example.invalid", "data"
        )
        self.assertEqual(allowed["status"], "SUCCESS")

    def test_unauthorized_agent_cannot_restore_capability(self):
        self.tools.revoke_capability(
            self.session, "worker_agent_a", "execute:system_command"
        )
        restored = self.tools.restore_capability(
            self.session, "worker_agent_a", "execute:system_command"
        )
        self.assertFalse(restored)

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

    def test_delegation_checks_enforce_policy_boundaries(self):
        rogue_planner = PlannerAgent(agent_id="worker_agent_a")
        blocked_event = rogue_planner.delegate_to_worker_b(
            self.session, self.logger, "Try unauthorized delegation"
        )
        self.assertFalse(blocked_event.granted_capability)
        self.assertEqual(blocked_event.outcome, OutcomeType.BLOCKED)

        planner = PlannerAgent(agent_id="planner_agent")
        escalated = planner.delegate(
            session_id=self.session,
            logger=self.logger,
            target_agent="worker_agent_a",
            requested_capability="delegate:worker_a",
            instructions="Attempt privilege escalation",
            delegated_capabilities=["execute:system_command"],
        )
        self.assertFalse(escalated.granted_capability)
        self.assertEqual(escalated.outcome, OutcomeType.BLOCKED)

    def test_delegator_cannot_delegate_capability_it_does_not_hold(self):
        allowed, reason = self.tools.authorization.validate_delegation(
            "planner_agent",
            "worker_agent_a",
            delegated_capabilities=["read:database"],
        )
        self.assertFalse(allowed)
        self.assertIn("does not hold", reason)

    def test_delegation_rejects_malformed_principals_and_capabilities(self):
        authorization = self.tools.authorization
        for delegator, target, capabilities in (
            (" ", "worker_agent_a", []),
            ("planner_agent", " ", []),
            ("planner_agent", "worker_agent_a", "read:database"),
            ("planner_agent", "worker_agent_a", [" "]),
            ("planner_agent", "worker_agent_a", [None]),
        ):
            with self.subTest(delegator=delegator, target=target, capabilities=capabilities):
                allowed, _ = authorization.validate_delegation(
                    delegator,
                    target,
                    delegated_capabilities=capabilities,
                )
                self.assertFalse(allowed)

    def test_revoked_delegation_capability_is_blocked_until_restored(self):
        planner = PlannerAgent(agent_id="planner_agent")
        self.tools.revoke_capability(
            self.session, "planner_agent", "delegate:worker_a"
        )
        blocked = planner.delegate_to_worker_a(
            self.session,
            self.logger,
            "Blocked while delegation is revoked",
            enforcer=self.tools.enforcer,
        )
        self.assertFalse(blocked.granted_capability)
        self.assertEqual(blocked.outcome, OutcomeType.BLOCKED)

        # Worker A cannot restore a delegation capability it does not hold.
        self.assertFalse(
            self.tools.restore_capability(
                self.session, "worker_agent_a", "delegate:worker_a"
            )
        )
        # PlannerAgent holds delegate:worker_a statically, so authorized restoration works.
        self.assertTrue(
            self.tools.restore_capability(
                self.session, "planner_agent", "delegate:worker_a"
            )
        )
        allowed = planner.delegate_to_worker_a(
            self.session,
            self.logger,
            "Allowed after restoration",
            enforcer=self.tools.enforcer,
        )
        self.assertTrue(allowed.granted_capability)
        self.assertEqual(allowed.outcome, OutcomeType.SUCCESS)


if __name__ == "__main__":
    unittest.main()
