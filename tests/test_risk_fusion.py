"""Deterministic regression matrix for current confidence-aware fusion policy."""
import unittest
from src.risk_engine.engine import RiskEngine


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
        self.result = {
            "available": available,
            "predicted_class": prediction if available else None,
            "confidence": confidence if available else 0.0,
            "probabilities": {},
            "reason": None if available else "test unavailable",
        }
    def predict(self, events):
        return self.result


class FusionPolicyTests(unittest.TestCase):
    def engine(self, semantic="NORMAL", gin="NORMAL",
               semantic_conf=0.95, gin_conf=0.95,
               semantic_available=True, gin_available=True):
        engine = RiskEngine.__new__(RiskEngine)
        engine.semantic_pipeline = (
            FakeSemantic(semantic, semantic_conf) if semantic_available else None
        )
        engine.gin_inference = FakeGIN(gin, gin_conf, gin_available) if gin_available else None
        engine.semantic_error = None if semantic_available else "unavailable"
        engine.gin_error = None if gin_available else "unavailable"
        engine.gin_version = "v5"
        return engine

    def evaluate(self, engine, score=0.0, text="neutral test context"):
        structural = type("Structural", (), {"structural_score": score})()
        return engine.evaluate(
            events=[type("Event", (), {"text_context": text})()],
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
        result = self.evaluate(self.engine(
            semantic="SUSPICIOUS_EXPLOITATION",
            gin="SUSPICIOUS_EXPLOITATION",
        ))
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
        result = self.evaluate(self.engine(
            semantic_available=False, gin="NORMAL", gin_available=True
        ))
        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")
        self.assertTrue(result["detector_degraded"])

    def test_gin_detector_unavailable_fails_safe_even_if_semantic_is_normal(self):
        result = self.evaluate(self.engine(
            semantic="NORMAL", semantic_available=True, gin_available=False
        ))
        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")
        self.assertTrue(result["detector_degraded"])

    def test_all_ml_unavailable_fails_safe(self):
        result = self.evaluate(self.engine(
            semantic_available=False, gin_available=False
        ))
        self.assertEqual(result["decision_mode"], "FAIL_SAFE")
        self.assertEqual(result["action"], "REVOKE_CAPABILITY")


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
