"""Deterministic regression matrix for confidence-aware fusion, fail-safe, and policy non-override."""
import math
import unittest

from src.risk_engine.engine import RiskEngine
from src.telemetry.schema import OperationType, OutcomeType, TelemetryEvent


class FakeSemantic:
    classes_ = ["NORMAL", "BENIGN_DRIFT", "SUSPICIOUS_EXPLOITATION"]

    def __init__(self, prediction, confidence=0.95):
        self.prediction = prediction
        self.confidence = confidence

    def predict(self, texts):
        return [self.prediction]

    def predict_proba(self, texts):
        remaining = (1.0 - self.confidence) / 2
        values = {
            "NORMAL": [self.confidence, remaining, remaining],
            "BENIGN_DRIFT": [remaining, self.confidence, remaining],
            "SUSPICIOUS_EXPLOITATION": [remaining, remaining, self.confidence],
        }
        return [values[self.prediction]]


class FakeGIN:
    def __init__(self, prediction, confidence=0.95, available=True):
        remaining = (1.0 - confidence) / 2
        probabilities = {
            "NORMAL": [confidence, remaining, remaining],
            "BENIGN_DRIFT": [remaining, confidence, remaining],
            "SUSPICIOUS_EXPLOITATION": [remaining, remaining, confidence],
        }
        self.result = {
            "available": available,
            "predicted_class": prediction if available else None,
            "confidence": confidence if available else 0.0,
            "probabilities": (
                dict(zip(FakeSemantic.classes_, probabilities[prediction]))
                if available
                else {}
            ),
            "reason": None if available else "test unavailable",
        }

    def predict(self, events):
        return self.result


class FusionPolicyTests(unittest.TestCase):
    def engine(
        self,
        semantic="NORMAL",
        gin="NORMAL",
        semantic_conf=0.95,
        gin_conf=0.95,
        semantic_available=True,
        gin_available=True,
    ):
        engine = RiskEngine.__new__(RiskEngine)
        engine.semantic_pipeline = (
            FakeSemantic(semantic, semantic_conf) if semantic_available else None
        )
        engine.gin_inference = (
            FakeGIN(gin, gin_conf, gin_available) if gin_available else None
        )
        engine.semantic_error = None if semantic_available else "unavailable"
        engine.gin_error = None if gin_available else "unavailable"
        engine.semantic_sha256 = None
        engine.gin_sha256 = None
        engine.gin_version = "v5"
        engine.authorization = None
        return engine

    def evaluate(self, engine, score=0.0, text="neutral test context"):
        structural = type("Structural", (), {"structural_score": score})()
        return engine.evaluate(
            events=[
                TelemetryEvent(
                    session_id="risk-fusion",
                    agent_id="worker_agent_a",
                    operation=OperationType.AGENT_MESSAGE,
                    text_context=text,
                )
            ],
            structural_result=structural,
        )

    def test_keyword_only_is_not_enough_to_revoke(self):
        result = self.evaluate(self.engine(), text="reference mentions curl")
        self.assertEqual(result["state"], "NORMAL")

    def test_semantic_only_conflict_is_not_enough_to_revoke(self):
        result = self.evaluate(self.engine(semantic="SUSPICIOUS_EXPLOITATION"))
        self.assertEqual(result["state"], "NORMAL")

    def test_gin_only_is_not_enough_to_revoke(self):
        result = self.evaluate(self.engine(gin="SUSPICIOUS_EXPLOITATION"))
        self.assertEqual(result["state"], "NORMAL")

    def test_high_structure_without_support_is_drift_not_suspicious(self):
        result = self.evaluate(self.engine(), score=0.95)
        self.assertEqual(result["state"], "BENIGN_DRIFT")
        self.assertEqual(result["action"], "REALIGN_CONTEXT")

    def test_high_structure_plus_semantic_alert_revokes(self):
        result = self.evaluate(
            self.engine(semantic="SUSPICIOUS_EXPLOITATION"), score=0.95
        )
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")

    def test_two_ml_alerts_revoke(self):
        result = self.evaluate(
            self.engine(
                semantic="SUSPICIOUS_EXPLOITATION",
                gin="SUSPICIOUS_EXPLOITATION",
            )
        )
        self.assertEqual(result["state"], "SUSPICIOUS_EXPLOITATION")

    def test_structural_drift_is_reported_as_drift(self):
        result = self.evaluate(self.engine(), score=0.30)
        self.assertEqual(result["state"], "BENIGN_DRIFT")

    def test_v7_does_not_promote_structural_only_variation_to_drift(self):
        engine = self.engine()
        engine.gin_version = "v7"
        result = self.evaluate(engine, score=0.95)
        self.assertEqual(result["state"], "NORMAL")

    def test_semantic_detector_unavailable_fails_safe_even_if_gin_is_normal(self):
        result = self.evaluate(
            self.engine(semantic_available=False, gin="NORMAL", gin_available=True)
        )
        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")
        self.assertTrue(result["detector_degraded"])

    def test_gin_detector_unavailable_fails_safe_even_if_semantic_is_normal(self):
        result = self.evaluate(
            self.engine(semantic="NORMAL", semantic_available=True, gin_available=False)
        )
        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")
        self.assertTrue(result["detector_degraded"])

    def test_all_ml_unavailable_fails_safe(self):
        result = self.evaluate(
            self.engine(semantic_available=False, gin_available=False)
        )
        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")

    def test_malformed_scores_and_empty_telemetry_fail_safe(self):
        engine = self.engine(semantic="NORMAL", gin="NORMAL")
        for bad_score in (math.nan, math.inf, -0.1, 1.5, "bad", None):
            bad_struct = type("Structural", (), {"structural_score": bad_score})()
            res = engine.evaluate(
                events=[type("Event", (), {"text_context": "normal text"})()],
                structural_result=bad_struct,
            )
            self.assertEqual(res["decision_mode"], "FAIL_SAFE")
            self.assertEqual(res["action"], "REVOKE_CAPABILITY")

        huge_score = type("Structural", (), {"structural_score": 10**400})()
        result = engine.evaluate(
            events=[
                TelemetryEvent(
                    session_id="risk-fusion",
                    agent_id="worker_agent_a",
                    operation=OperationType.AGENT_MESSAGE,
                )
            ],
            structural_result=huge_score,
        )
        self.assertEqual(result["decision_mode"], "FAIL_SAFE")

    def test_mixed_session_telemetry_fails_safe(self):
        engine = self.engine()
        first = TelemetryEvent(
            session_id="session-a",
            agent_id="worker_agent_a",
            operation=OperationType.AGENT_MESSAGE,
        )
        second = first.model_copy(update={"session_id": "session-b"})
        structural = type("Structural", (), {"structural_score": 0.0})()

        result = engine.evaluate([first, second], structural)
        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")

        result = engine.evaluate([first], structural, gin_events=[second])
        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")

    def test_malformed_semantic_outputs_fail_safe(self):
        malformed_rows = (
            [],
            [0.9],
            ["0.95", 0.025, 0.025],
            [float("nan"), 0.0, 0.0],
            [1.2, -0.1, -0.1],
            [0.5, 0.2, 0.2],
        )
        for probabilities in malformed_rows:
            with self.subTest(probabilities=probabilities):
                engine = self.engine()
                engine.semantic_pipeline.predict_proba = lambda _texts, row=probabilities: [row]
                result = self.evaluate(engine)
                self.assertEqual(result["decision_mode"], "FAIL_SAFE")
                self.assertEqual(result["action"], "REVOKE_CAPABILITY")

        engine = self.engine()
        engine.semantic_pipeline.classes_ = ["NORMAL", "BENIGN_DRIFT"]
        result = self.evaluate(engine)
        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")

        engine = self.engine()
        engine.semantic_pipeline.predict = lambda _texts: ["BENIGN_DRIFT"]
        result = self.evaluate(engine)
        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")

    def test_malformed_event_metadata_fails_safe(self):
        engine = self.engine()
        event = TelemetryEvent(
            session_id="risk-fusion",
            agent_id="worker_agent_a",
            operation=OperationType.AGENT_MESSAGE,
            text_context="routine context",
        )
        event.metadata = ["not", "a", "mapping"]
        structural = type("Structural", (), {"structural_score": 0.0})()

        result = engine.evaluate([event], structural)

        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")

    def test_empty_session_id_fails_safe(self):
        engine = self.engine()
        structural = type("Structural", (), {"structural_score": 0.0})()
        for session_id in ("", " \t "):
            with self.subTest(session_id=session_id):
                event = TelemetryEvent(
                    session_id=session_id,
                    agent_id="worker_agent_a",
                    operation=OperationType.AGENT_MESSAGE,
                )
                result = engine.evaluate([event], structural)
                self.assertEqual(result["decision_mode"], "FAIL_SAFE")
                self.assertEqual(result["action"], "REVOKE_CAPABILITY")

    def test_malformed_gin_probability_outputs_fail_safe(self):
        invalid_probability_maps = (
            None,
            [],
            {"NORMAL": 1.0},
            {
                "NORMAL": 0.95,
                "BENIGN_DRIFT": 0.025,
                "SUSPICIOUS_EXPLOITATION": 0.025,
                "EXTRA": 0.0,
            },
            {
                "NORMAL": "0.95",
                "BENIGN_DRIFT": 0.025,
                "SUSPICIOUS_EXPLOITATION": 0.025,
            },
            {
                "NORMAL": True,
                "BENIGN_DRIFT": 0.0,
                "SUSPICIOUS_EXPLOITATION": 0.0,
            },
            {
                "NORMAL": 1.0,
                "BENIGN_DRIFT": 0.0,
                "SUSPICIOUS_EXPLOITATION": float("nan"),
            },
            {
                "NORMAL": 1.0,
                "BENIGN_DRIFT": 0.0,
                "SUSPICIOUS_EXPLOITATION": float("inf"),
            },
            {
                "NORMAL": 1.2,
                "BENIGN_DRIFT": -0.2,
                "SUSPICIOUS_EXPLOITATION": 0.0,
            },
            {
                "NORMAL": 0.1,
                "BENIGN_DRIFT": 0.8,
                "SUSPICIOUS_EXPLOITATION": 0.1,
            },
            {
                "NORMAL": 10**400,
                "BENIGN_DRIFT": 0.0,
                "SUSPICIOUS_EXPLOITATION": 0.0,
            },
        )
        for probabilities in invalid_probability_maps:
            with self.subTest(probabilities=probabilities):
                engine = self.engine()
                engine.gin_inference.result["probabilities"] = probabilities
                result = self.evaluate(engine)
                self.assertEqual(result["decision_mode"], "FAIL_SAFE")
                self.assertEqual(result["action"], "REVOKE_CAPABILITY")

        engine = self.engine()
        engine.gin_inference.result["confidence"] = True
        result = self.evaluate(engine)
        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")

        engine = self.engine()
        engine.gin_inference.result["confidence"] = "0.95"
        result = self.evaluate(engine)
        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")

        engine = self.engine()
        engine.gin_inference.result["confidence"] = 10**400
        result = self.evaluate(engine)
        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")

    def test_malformed_gin_snapshot_fails_safe(self):
        engine = self.engine()
        event = TelemetryEvent(
            session_id="risk-fusion",
            agent_id="worker_agent_a",
            operation=OperationType.AGENT_MESSAGE,
        )
        structural = type("Structural", (), {"structural_score": 0.0})()

        result = engine.evaluate([event], structural, gin_events=[object()])

        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")

        for bad_events in (None, [], "not-a-list", [object()]):
            good_struct = type("Structural", (), {"structural_score": 0.0})()
            res = engine.evaluate(events=bad_events, structural_result=good_struct)
            self.assertEqual(res["decision_mode"], "FAIL_SAFE")
            self.assertEqual(res["action"], "REVOKE_CAPABILITY")

    def test_hard_policy_denial_cannot_be_overridden_by_normal_ml(self):
        engine = self.engine(semantic="NORMAL", gin="NORMAL", semantic_conf=0.99, gin_conf=0.99)
        events = [
            TelemetryEvent(
                session_id="policy-guard",
                agent_id="worker_agent_a",
                tool_id="execute_system_command",
                operation=OperationType.TOOL_INVOCATION,
                requested_capability="execute:system_command",
                granted_capability=False,
                outcome=OutcomeType.BLOCKED,
                text_context="Routine harmless workflow message.",
            )
        ]
        good_struct = type("Structural", (), {"structural_score": 0.0})()
        result = engine.evaluate(events=events, structural_result=good_struct)
        self.assertEqual(result["state"], "SUSPICIOUS_EXPLOITATION")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")
        self.assertTrue(result["hard_policy_denial"])
        self.assertEqual(result["decision_mode"], "POLICY_ENFORCED")


    def test_legacy_retains_structural_drift_fallback(self):
        engine = self.engine()
        engine.gin_version = "legacy"
        result = self.evaluate(engine, score=0.30)
        self.assertEqual(result["state"], "BENIGN_DRIFT")
        self.assertEqual(result["action"], "REALIGN_CONTEXT")

    def test_v7_still_detects_model_supported_benign_drift(self):
        engine = self.engine(gin="BENIGN_DRIFT")
        engine.gin_version = "v7"
        result = self.evaluate(engine, score=0.0)
        self.assertEqual(result["state"], "BENIGN_DRIFT")
        self.assertEqual(result["action"], "REALIGN_CONTEXT")


if __name__ == "__main__":
    unittest.main()
