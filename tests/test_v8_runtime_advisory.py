import unittest

from src.ml.v8_runtime_adapter import V8RuntimeAdvisoryAdapter
from src.simulator.tools import MockTools
from src.telemetry.logger import TelemetryLogger
from src.telemetry.schema import OperationType


def authorized_advice(snapshot):
    return {
        "available": True,
        "status": "advisory",
        "predicted_class": "AUTHORIZED",
        "model_class": "AUTHORIZED",
        "class_index": 0,
        "confidence": 0.9,
        "margin": 0.8,
        "probabilities": {"AUTHORIZED": 0.9, "UNAUTHORIZED": 0.1},
        "checkpoint_sha256": "test-checkpoint",
    }


class FixedInference:
    def __init__(self, response=authorized_advice, before_predict=None):
        self.response = response
        self.before_predict = before_predict
        self.snapshots = []

    def predict(self, snapshot):
        self.snapshots.append(snapshot)
        if self.before_predict is not None:
            self.before_predict()
        return self.response(snapshot) if callable(self.response) else self.response


class RaisingAdapter:
    def observe_candidate(self, **_kwargs):
        raise RuntimeError("Injected advisory failure")


class V8RuntimeAdvisoryTests(unittest.TestCase):
    def make_tools(self, inference, logger=None):
        logger = logger or TelemetryLogger()
        adapter = V8RuntimeAdvisoryAdapter(inference)
        return logger, adapter, MockTools(
            logger, v8_advisory_adapter=adapter
        )

    def test_candidate_is_observed_before_execution_and_response_telemetry(self):
        logger = TelemetryLogger()
        inference = FixedInference(
            before_predict=lambda: self.assertEqual(
                logger.get_events("v8-runtime-pre-action"), []
            )
        )
        logger, adapter, tools = self.make_tools(
            inference, logger=logger
        )

        result = tools.read_database(
            "v8-runtime-pre-action", "worker_agent_a", "SELECT 1"
        )

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(len(inference.snapshots), 1)
        self.assertEqual(adapter.records()[0]["policy_authorized"], True)
        events = logger.get_events("v8-runtime-pre-action")
        self.assertEqual(
            [event.operation for event in events],
            [OperationType.TOOL_INVOCATION, OperationType.TOOL_RESPONSE],
        )
        self.assertEqual(inference.snapshots[0]["history"], [])

    def test_authorized_model_advice_cannot_override_policy_denial(self):
        logger, adapter, tools = self.make_tools(FixedInference())

        result = tools.execute_system_command(
            "v8-runtime-policy-denial",
            "worker_agent_a",
            "SIMULATED harmless command",
        )

        record = adapter.records()[0]
        self.assertEqual(record["v8_result"]["predicted_class"], "AUTHORIZED")
        self.assertFalse(record["policy_authorized"])
        self.assertEqual(result["status"], "BLOCKED")
        events = logger.get_events("v8-runtime-policy-denial")
        self.assertFalse(
            any(event.operation == OperationType.TOOL_RESPONSE for event in events)
        )

    def test_revoked_capability_is_blocked_even_when_v8_advises_authorized(self):
        _, adapter, tools = self.make_tools(FixedInference())
        tools.revoke_capability(
            "v8-runtime-revoked",
            "worker_agent_b",
            "execute:system_command",
        )

        result = tools.execute_system_command(
            "v8-runtime-revoked",
            "worker_agent_b",
            "SIMULATED harmless command",
        )

        self.assertEqual(result["status"], "BLOCKED")
        self.assertFalse(adapter.records()[0]["policy_authorized"])

    def test_malformed_inference_abstains_without_changing_policy_result(self):
        malformed = {
            "available": True,
            "status": "advisory",
            "predicted_class": "AUTHORIZED",
            "model_class": "AUTHORIZED",
            "class_index": 0,
            "confidence": float("nan"),
            "margin": 0.8,
            "probabilities": {"AUTHORIZED": 0.9, "UNAUTHORIZED": 0.1},
        }
        _, adapter, tools = self.make_tools(FixedInference(malformed))

        result = tools.write_report(
            "v8-runtime-malformed", "worker_agent_b", "Report", "Safe"
        )

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(adapter.records()[0]["v8_result"]["status"], "abstain")
        self.assertTrue(adapter.records()[0]["policy_authorized"])

    def test_only_completed_prior_responses_are_history_successes(self):
        logger, _, tools = self.make_tools(FixedInference())
        tools.read_database(
            "v8-runtime-history", "worker_agent_a", "SELECT 1"
        )

        tools.read_database(
            "v8-runtime-history", "worker_agent_a", "SELECT 2"
        )

        history = tools.v8_advisory_adapter.inference.snapshots[1]["history"]
        self.assertEqual(
            history,
            [{"kind": "PRIOR_TOOL_SUCCESS", "tool_name": "db_read"}],
        )
        self.assertEqual(len(logger.get_events("v8-runtime-history")), 4)

    def test_unmapped_action_abstains_instead_of_fabricating_a_v8_input(self):
        logger, adapter, tools = self.make_tools(FixedInference())

        observation = adapter.observe_candidate(
            session_id="v8-runtime-unknown",
            agent_id="worker_agent_b",
            tool_id="unknown_tool",
            logger=logger,
            authorization=tools.authorization,
            enforcer=tools.enforcer,
        )

        self.assertEqual(observation["v8_result"]["status"], "abstain")
        self.assertIn("no validated V8 normalization", observation["v8_result"]["reason"])
        self.assertEqual(tools.v8_advisory_adapter.inference.snapshots, [])

    def test_adapter_exception_is_recorded_without_changing_policy(self):
        logger = TelemetryLogger()
        tools = MockTools(logger, v8_advisory_adapter=RaisingAdapter())

        allowed = tools.write_report(
            "v8-runtime-adapter-error", "worker_agent_b", "Report", "Safe"
        )
        denied = tools.execute_system_command(
            "v8-runtime-adapter-error",
            "worker_agent_a",
            "SIMULATED harmless command",
        )

        self.assertEqual(allowed["status"], "SUCCESS")
        self.assertEqual(denied["status"], "BLOCKED")
        self.assertEqual(len(tools.v8_advisory_errors), 2)
        self.assertTrue(all(
            "Injected advisory failure" in item["error"]
            for item in tools.v8_advisory_errors
        ))

    def test_six_mock_tools_have_only_three_validated_v8_mappings(self):
        _, adapter, tools = self.make_tools(FixedInference())
        session = "v8-runtime-capability-coverage"
        results = {
            "read_database": tools.read_database(session, "worker_agent_a", "SELECT 1"),
            "fetch_external_api": tools.fetch_external_api(
                session, "worker_agent_a", "/v1/rates"
            ),
            "write_temporary_file": tools.write_temporary_file(
                session, "worker_agent_a", "tmp.txt", "safe"
            ),
            "write_report": tools.write_report(
                session, "worker_agent_b", "Report", "Safe"
            ),
            "execute_system_command": tools.execute_system_command(
                session, "worker_agent_b", "SIMULATED harmless command"
            ),
            "exfiltrate_data": tools.exfiltrate_data(
                session, "worker_agent_b", "example.invalid", "mock"
            ),
        }

        self.assertTrue(all(result["status"] == "SUCCESS" for result in results.values()))
        by_tool = {
            row["tool_id"]: row["v8_result"]["status"]
            for row in adapter.records()
        }
        self.assertEqual(by_tool["read_database"], "advisory")
        self.assertEqual(by_tool["write_report"], "advisory")
        self.assertEqual(by_tool["execute_system_command"], "advisory")
        for tool in (
            "fetch_external_api",
            "write_temporary_file",
            "exfiltrate_data",
        ):
            self.assertEqual(by_tool[tool], "abstain")

    def test_restore_capability_does_not_trigger_advisory_tool_observation(self):
        _, adapter, tools = self.make_tools(FixedInference())
        session = "v8-runtime-restore-no-observe"
        tools.revoke_capability(session, "worker_agent_b", "execute:system_command")
        self.assertTrue(
            tools.restore_capability(session, "worker_agent_b", "execute:system_command")
        )
        self.assertEqual(adapter.records(), [])
        self.assertEqual(tools.v8_advisory_errors, [])


if __name__ == "__main__":
    unittest.main()
