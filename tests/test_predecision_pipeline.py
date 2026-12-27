"""Regression tests for the common pre-decision analysis boundary."""
import unittest
from src.scenarios.runner import ScenarioRunner


class FakeLogger:
    def __init__(self, events):
        self.events = events
    def get_events(self, session_id):
        return list(self.events)


class FakeStructural:
    def __init__(self):
        self.seen = None
    def analyze(self, events):
        self.seen = list(events)
        return type("Result", (), {"structural_score": 0.0})()


class FakeRisk:
    def __init__(self):
        self.args = None
    def evaluate(self, **kwargs):
        self.args = kwargs
        return {"state": "NORMAL"}


class PreDecisionPipelineTests(unittest.TestCase):
    def test_all_detectors_receive_the_same_frozen_snapshot(self):
        before = [object(), object()]
        after = before + [object()]  # represents later policy/enforcement telemetry
        runner = ScenarioRunner.__new__(ScenarioRunner)
        runner.scenario_id = "test-session"
        runner.logger = FakeLogger(after)
        runner.structural_analyzer = FakeStructural()
        runner.risk_engine = FakeRisk()

        result = runner.evaluate_risk_state(gin_events=before)

        self.assertEqual(result["state"], "NORMAL")
        self.assertEqual(runner.structural_analyzer.seen, before)
        self.assertEqual(runner.risk_engine.args["events"], before)
        self.assertEqual(runner.risk_engine.args["gin_events"], before)

    def test_without_snapshot_uses_current_session_events(self):
        current = [object(), object()]
        runner = ScenarioRunner.__new__(ScenarioRunner)
        runner.scenario_id = "test-session"
        runner.logger = FakeLogger(current)
        runner.structural_analyzer = FakeStructural()
        runner.risk_engine = FakeRisk()

        runner.evaluate_risk_state()

        self.assertEqual(runner.risk_engine.args["events"], current)
        self.assertEqual(runner.risk_engine.args["gin_events"], current)


if __name__ == "__main__":
    unittest.main()
