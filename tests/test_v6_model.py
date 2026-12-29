import os
import unittest
from pathlib import Path
from unittest.mock import patch

from src.analyzer.structural import StructuralAnalyzer
from src.dashboard.backend_adapter import inspect_backend_status
from src.ml.inference_v6 import TrustLockGINInferenceV6
from src.ml.integrity import load_hash_manifest
from src.ml.v5_features import CLASS_NAMES, FEATURE_SCHEMA, NODE_DIM
from src.risk_engine.engine import RiskEngine
from src.telemetry.schema import OperationType, TelemetryEvent


class V6RuntimeTests(unittest.TestCase):
    def test_v6_runtime_selection_checks_hash_schema_and_predicts(self):
        manifest = load_hash_manifest()
        expected_hash = manifest["models/trustlock_gin_clean_v6.pth"]
        events = [
            TelemetryEvent(
                session_id="v6-runtime",
                agent_id="planner_agent",
                operation=OperationType.AGENT_MESSAGE,
                metadata={"target_agent": "worker_agent_a"},
            ),
            TelemetryEvent(
                session_id="v6-runtime",
                agent_id="worker_agent_a",
                operation=OperationType.AGENT_MESSAGE,
                metadata={"target_agent": "planner_agent"},
            ),
        ]

        with patch.dict(os.environ, {"TRUSTLOCK_GIN_VERSION": "v6"}):
            engine = RiskEngine()
            status = inspect_backend_status()

        self.assertIsInstance(engine.gin_inference, TrustLockGINInferenceV6)
        self.assertEqual(engine.gin_version, "v6")
        self.assertEqual(engine.gin_inference.checkpoint_sha256, expected_hash)
        self.assertEqual(
            Path(engine.gin_inference.checkpoint_path).name,
            "trustlock_gin_clean_v6.pth",
        )
        self.assertEqual(status["gin_feature_schema"], FEATURE_SCHEMA)
        self.assertEqual(status["gin_node_feature_dim"], NODE_DIM)
        self.assertTrue(status["gin_checkpoint_integrity_ok"])

        prediction = engine.gin_inference.predict(events)
        self.assertTrue(prediction["available"])
        self.assertIn(prediction["predicted_class"], CLASS_NAMES)

        structural = StructuralAnalyzer().analyze(events)
        decision = engine.evaluate(events, structural, gin_events=events)
        self.assertTrue(decision["gin_available"], decision.get("gin_reason"))
        self.assertEqual(decision["gin_version"], "v6")

    def test_v6_runtime_rejects_checkpoint_hash_mismatch(self):
        with self.assertRaisesRegex(ValueError, "integrity verification failed"):
            TrustLockGINInferenceV6(expected_sha256="0" * 64)
