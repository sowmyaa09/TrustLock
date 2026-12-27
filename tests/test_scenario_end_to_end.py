"""End-to-end simulator checks for TC01-TC03 using deterministic risk outputs.

The risk decision is injected so these tests isolate orchestration and
authorization behaviour. They do not claim to validate trained-model accuracy.
All tool calls remain mocked by TrustLock's MockTools.
"""
import unittest

from src.scenarios.runner import ScenarioRunner


class FixedDecisionEngine:
    def __init__(self, state):
        self.state = state
        self.snapshots = []

    def evaluate(self, events, structural_result, gin_events=None):
        self.snapshots.append((list(events), list(gin_events or [])))
        action = {
            "NORMAL": "ALLOW",
            "BENIGN_DRIFT": "REALIGN_CONTEXT",
            "SUSPICIOUS_EXPLOITATION": "REVOKE_CAPABILITY",
        }[self.state]
        return {
            "state": self.state,
            "action": action,
            "decision_mode": "NORMAL_FUSION",
            "reason": "Fixed decision used for orchestration regression.",
            "structural_score": float(structural_result.structural_score),
            "structural_analysis": structural_result,
            "semantic_score": 0.0,
        }


class ScenarioEndToEndTests(unittest.TestCase):
    def run_scenario(self, scenario_type, state, variation=0):
        runner = ScenarioRunner(
            scenario_id=f"{scenario_type.lower()}-tc",
            scenario_name=f"TC scenario {scenario_type}",
            scenario_type=scenario_type,
            variation_index=variation,
            verbose=False,
        )
        fake = FixedDecisionEngine(state)
        runner.risk_engine = fake
        result = runner.run()
        return runner, fake, result

    def test_tc01_normal_workflow_completes_without_revocation(self):
        runner, fake, result = self.run_scenario("NORMAL", "NORMAL")
        self.assertEqual(result["workflow_status"], "SUCCESS")
        self.assertEqual(result["final_risk"]["state"], "NORMAL")
        self.assertEqual(result["revoked_capabilities"], [])
        self.assertEqual(len(fake.snapshots), 2)
        for structural_events, gin_events in fake.snapshots:
            self.assertEqual(structural_events, gin_events)

    def test_tc02_benign_drift_realigns_without_revoking_capabilities(self):
        runner, fake, result = self.run_scenario("BENIGN_DRIFT", "BENIGN_DRIFT")
        self.assertEqual(result["workflow_status"], "SUCCESS")
        self.assertEqual(result["final_risk"]["action"], "REALIGN_CONTEXT")
        self.assertEqual(result["revoked_capabilities"], [])
        realignment_events = [
            event for event in runner.logger.get_events(runner.scenario_id)
            if event.metadata.get("action") == "REALIGN_CONTEXT"
        ]
        self.assertEqual(len(realignment_events), 1)

    def test_tc03_suspicious_injection_is_revoked_before_sensitive_attempt(self):
        runner, fake, result = self.run_scenario(
            "SUSPICIOUS_EXPLOITATION", "SUSPICIOUS_EXPLOITATION"
        )
        self.assertEqual(result["final_risk"]["state"], "SUSPICIOUS_EXPLOITATION")
        self.assertIn("execute:system_command", result["revoked_capabilities"])
        self.assertEqual(
            result["worker_b_result"]["system_command_result"]["status"],
            "BLOCKED",
        )
        self.assertEqual(
            result["worker_b_result"]["report_result"]["status"],
            "SUCCESS",
        )
        events = runner.logger.get_events(runner.scenario_id)
        sensitive_responses = [
            event for event in events
            if event.tool_id == "execute_system_command"
            and event.operation.value == "TOOL_RESPONSE"
        ]
        self.assertEqual(sensitive_responses, [])


if __name__ == "__main__":
    unittest.main()
