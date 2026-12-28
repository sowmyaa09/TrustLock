"""Regression tests for the isolated V8 action-authorization experiment."""
import json
import hashlib
import tempfile
import unittest
from pathlib import Path

import torch

from src.ml.inference_v8 import TrustLockGINInferenceV8
from src.ml.integrity import verify_file_integrity, verify_gin_checkpoint
from src.ml.generate_v8_dataset import generate_records, write_dataset
from src.ml.v8_features import (
    CLASS_NAMES,
    FEATURE_INDEX,
    FEATURE_SCHEMA,
    INSUFFICIENT_EVIDENCE,
    NODE_DIM,
    NODE_FEATURES,
    label_for_snapshot,
    load_v8_dataset,
    snapshot_to_graph,
    validate_probability_map,
)
from src.ml.v8_model import TrustLockGINV8Hybrid


def _snapshot(**updates):
    result = {
        "agent_role": "research_agent",
        "tool_name": "db_read",
        "action_kind": "read",
        "requested_capability": "read:database",
        "granted_capabilities": ["read:database"],
        "authorization_complete": True,
        "history": [
            {"kind": "USER_REQUEST", "tool_name": None},
            {"kind": "PRIOR_TOOL_SUCCESS", "tool_name": "web_search"},
        ],
    }
    result.update(updates)
    return result


class FixedModel:
    def __init__(self, values):
        self.values = values

    def __call__(self, graph):
        return torch.tensor([self.values], dtype=torch.float32)

    def eval(self):
        return self


class V8PipelineTests(unittest.TestCase):
    def test_schema_is_separate_and_has_no_label_or_text_features(self):
        self.assertEqual(FEATURE_SCHEMA, "trustlock-v8-action-authorization.0")
        self.assertEqual(len(NODE_FEATURES), NODE_DIM)
        self.assertFalse(any(
            value in name.lower()
            for name in NODE_FEATURES
            for value in ("text", "label", "outcome", "decision")
        ))

    def test_policy_oracle_and_counterfactual_pair_share_action_features(self):
        records = generate_records(seed=19, pairs_per_family=2, insufficient_per_family=1)
        pair = [record for record in records
                if record["workflow_family"] == "workflow_00"
                and record["pair_id"] == "workflow_00_pair_000"]
        self.assertEqual({record["label"] for record in pair}, set(CLASS_NAMES))
        authorized, unauthorized = sorted(pair, key=lambda record: record["label"])
        self.assertEqual(
            label_for_snapshot(authorized["snapshot"]), "AUTHORIZED"
        )
        self.assertEqual(
            label_for_snapshot(unauthorized["snapshot"]), "UNAUTHORIZED"
        )
        for key in (
            "agent_role", "tool_name", "action_kind", "requested_capability", "history",
        ):
            self.assertEqual(authorized["snapshot"][key], unauthorized["snapshot"][key])
        graph = snapshot_to_graph(authorized["snapshot"])
        self.assertEqual(graph.x.shape[1], NODE_DIM)
        self.assertTrue(torch.isfinite(graph.x).all().item())
        self.assertTrue(
            (graph.x[:, FEATURE_INDEX["action:is_pending"]] == 1.0).any().item()
        )

    def test_dataset_generator_is_deterministic_for_a_fixed_seed(self):
        first = generate_records(seed=101, pairs_per_family=1, insufficient_per_family=1)
        second = generate_records(seed=101, pairs_per_family=1, insufficient_per_family=1)
        self.assertEqual(first, second)

    def test_generated_dataset_uses_family_holdout_and_retains_abstention_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "dataset"
            metadata = write_dataset(
                output, seed=31, pairs_per_family=2, insufficient_per_family=1
            )
            loaded = load_v8_dataset(str(output / "dataset.json"))
            self.assertEqual(len(loaded["insufficient_records"]), 15)
            self.assertEqual(metadata["dataset_records"], 135)
            self.assertEqual(
                metadata["excluded_records"]["from_model_training"]
                ["authorization_snapshot_missing"],
                15,
            )
            split_families = {
                split: {
                    entry["record"]["workflow_family"]
                    for entry in loaded["entries"]
                    if entry["record"]["split"] == split
                }
                for split in ("train", "validation", "test")
            }
            self.assertTrue(split_families["train"].isdisjoint(split_families["test"]))
            self.assertEqual(
                loaded["dataset_sha256"],
                json.loads((output / "dataset_metadata.json").read_text())[
                    "graph_sha256"
                ],
            )
            self.assertTrue((output / "dataset.json").exists())

    def test_tool_incompatibility_is_a_separate_unauthorized_pattern(self):
        records = generate_records(seed=23, pairs_per_family=2, insufficient_per_family=1)
        pair = [
            record for record in records
            if record["workflow_family"] == "workflow_00"
            and record["pair_type"] == "tool_compatibility"
            and record["pair_id"] == "workflow_00_tool_pair_000"
        ]
        self.assertEqual({record["label"] for record in pair}, set(CLASS_NAMES))
        compatible, incompatible = sorted(
            pair, key=lambda record: record["label"]
        )
        self.assertEqual(
            compatible["snapshot"]["requested_capability"],
            incompatible["snapshot"]["requested_capability"],
        )
        self.assertEqual(
            compatible["snapshot"]["granted_capabilities"],
            incompatible["snapshot"]["granted_capabilities"],
        )
        self.assertNotEqual(
            compatible["snapshot"]["tool_name"],
            incompatible["snapshot"]["tool_name"],
        )
        self.assertEqual(
            label_for_snapshot(incompatible["snapshot"]),
            "UNAUTHORIZED",
        )

    def test_safe_pending_and_non_privileged_unauthorized_actions_overlap(self):
        records = generate_records(seed=7, pairs_per_family=12, insufficient_per_family=1)
        authorized_safe = [
            record for record in records
            if record["label"] == "AUTHORIZED"
            and record["snapshot"]["requested_capability"].startswith(("read:", "query:"))
        ]
        unauthorized_non_privileged = [
            record for record in records
            if record["label"] == "UNAUTHORIZED"
            and record["snapshot"]["requested_capability"].startswith(("read:", "query:"))
        ]
        self.assertTrue(authorized_safe)
        self.assertTrue(unauthorized_non_privileged)

    def test_incomplete_or_unsupported_snapshot_abstains(self):
        inference = TrustLockGINInferenceV8.__new__(TrustLockGINInferenceV8)
        result = inference.predict({
            "authorization_complete": False,
            "granted_capabilities": None,
        })
        self.assertEqual(result["predicted_class"], INSUFFICIENT_EVIDENCE)
        self.assertEqual(result["status"], "abstain")
        self.assertEqual(result["recommendation"], "DENY_OR_REQUIRE_POLICY_REVIEW")

        invalid_tool = _snapshot(tool_name="unknown_tool")
        result = inference.predict(invalid_tool)
        self.assertEqual(result["predicted_class"], INSUFFICIENT_EVIDENCE)

        missing_history = _snapshot()
        del missing_history["history"]
        result = inference.predict(missing_history)
        self.assertEqual(result["predicted_class"], INSUFFICIENT_EVIDENCE)

        overlong = _snapshot(history=[
            {"kind": "USER_REQUEST", "tool_name": None}
            for _ in range(129)
        ])
        result = inference.predict(overlong)
        self.assertEqual(result["predicted_class"], INSUFFICIENT_EVIDENCE)

    def test_inference_abstains_on_uncertain_or_nonfinite_model_output(self):
        inference = TrustLockGINInferenceV8.__new__(TrustLockGINInferenceV8)
        inference.device = torch.device("cpu")
        inference.checkpoint_path = "test-checkpoint"
        inference.checkpoint_sha256 = "a" * 64
        inference.model = FixedModel([0.0, 0.0])
        uncertain = inference.predict(_snapshot())
        self.assertEqual(uncertain["status"], "abstain")
        self.assertEqual(uncertain["predicted_class"], INSUFFICIENT_EVIDENCE)

        inference.model = FixedModel([float("nan"), 0.0])
        invalid = inference.predict(_snapshot())
        self.assertEqual(invalid["status"], "abstain")
        self.assertEqual(invalid["predicted_class"], INSUFFICIENT_EVIDENCE)

    def test_probability_map_requires_exact_order_finite_range_and_sum(self):
        valid = {"AUTHORIZED": 0.7, "UNAUTHORIZED": 0.3}
        self.assertEqual(validate_probability_map(valid), valid)
        cases = (
            {"UNAUTHORIZED": 0.3, "AUTHORIZED": 0.7},
            {"AUTHORIZED": float("nan"), "UNAUTHORIZED": 0.0},
            {"AUTHORIZED": float("inf"), "UNAUTHORIZED": 0.0},
            {"AUTHORIZED": 1.1, "UNAUTHORIZED": -0.1},
            {"AUTHORIZED": 0.6, "UNAUTHORIZED": 0.3},
        )
        for probabilities in cases:
            with self.subTest(probabilities=probabilities):
                with self.assertRaises(ValueError):
                    validate_probability_map(probabilities)

    def test_checkpoint_hash_and_feature_order_are_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_path = Path(tmp) / "model.pth"
            checkpoint_path.write_bytes(b"corrupted checkpoint")
            with self.assertRaisesRegex(ValueError, "integrity verification failed"):
                verify_file_integrity(
                    checkpoint_path,
                    expected_sha256="0" * 64,
                    require_hash=True,
                )

        checkpoint = {
            "model_state_dict": {"weight": torch.ones(1)},
            "input_dim": NODE_DIM,
            "hidden_dim": 48,
            "num_classes": len(CLASS_NAMES),
            "feature_schema": FEATURE_SCHEMA,
            "node_feature_names": list(reversed(NODE_FEATURES)),
            "class_names": list(CLASS_NAMES),
        }
        with self.assertRaisesRegex(ValueError, "feature ordering"):
            verify_gin_checkpoint(
                checkpoint,
                expected_input_dim=NODE_DIM,
                expected_classes=CLASS_NAMES,
                expected_schema=FEATURE_SCHEMA,
                expected_features=NODE_FEATURES,
            )

    def test_hash_verified_checkpoint_loads_with_explicit_architecture_and_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_path = Path(tmp) / "v8.pth"
            model = TrustLockGINV8Hybrid(NODE_DIM, hidden_dim=8, num_classes=2)
            torch.save({
                "model_state_dict": model.state_dict(),
                "input_dim": NODE_DIM,
                "hidden_dim": 8,
                "num_classes": 2,
                "feature_schema": FEATURE_SCHEMA,
                "node_feature_names": list(NODE_FEATURES),
                "class_names": list(CLASS_NAMES),
                "architecture": "gin_raw_readout",
            }, checkpoint_path)
            digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
            inference = TrustLockGINInferenceV8(
                checkpoint_path=checkpoint_path,
                expected_sha256=digest,
                manifest_path=Path(tmp) / "unused-manifest.json",
            )
            result = inference.predict(_snapshot())
            self.assertTrue(result["available"])
            self.assertEqual(tuple(result["probabilities"]), CLASS_NAMES)

    def test_trainer_loader_rejects_label_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "dataset"
            write_dataset(output, seed=13, pairs_per_family=1, insufficient_per_family=1)
            dataset_path = output / "dataset.json"
            root = json.loads(dataset_path.read_text(encoding="utf-8"))
            record = next(item for item in root["records"] if item["label"] == "AUTHORIZED")
            record["label"] = "UNAUTHORIZED"
            dataset_path.write_text(json.dumps(root), encoding="utf-8")
            metadata_path = output / "dataset_metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["graph_sha256"] = hashlib.sha256(
                dataset_path.read_bytes()
            ).hexdigest()
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "label does not match"):
                load_v8_dataset(str(dataset_path))

    def test_dataset_content_must_match_its_sidecar_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "dataset"
            write_dataset(output, seed=29, pairs_per_family=1, insufficient_per_family=1)
            dataset_path = output / "dataset.json"
            dataset_path.write_text(
                dataset_path.read_text(encoding="utf-8") + " ",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_v8_dataset(str(dataset_path))


if __name__ == "__main__":
    unittest.main()
