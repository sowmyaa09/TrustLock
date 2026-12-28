"""Shape, permutation-invariance, and unseen-graph tests for V7 GIN (TC08)."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch_geometric.data import Data

from src.ml.inference_v7 import TrustLockGINInferenceV7
from src.ml.integrity import file_sha256
from src.ml.v7_features import CLASS_NAMES, FEATURE_SCHEMA, NODE_DIM, NODE_FEATURES
from src.ml.v7_model import TrustLockGINV7
from src.telemetry.schema import OperationType, OutcomeType, TelemetryEvent


class V7ModelTests(unittest.TestCase):
    def test_node_and_edge_permutations_preserve_graph_prediction(self):
        # A GIN graph-level classifier must not depend on arbitrary node IDs
        # or the order in which equivalent edges are serialized.
        torch.manual_seed(17)
        graph = Data(
            x=torch.rand((5, NODE_DIM), dtype=torch.float32),
            edge_index=torch.tensor(
                [[0, 1, 1, 2, 3, 4], [1, 2, 3, 4, 4, 0]],
                dtype=torch.long,
            ),
            num_nodes=5,
        )
        graph.batch = torch.zeros(5, dtype=torch.long)
        model = TrustLockGINV7(NODE_DIM)
        model.eval()

        order = torch.tensor([2, 0, 4, 1, 3], dtype=torch.long)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel())
        permuted = Data(
            x=graph.x[order],
            edge_index=inverse[graph.edge_index.flip(1)],
            num_nodes=graph.num_nodes,
        )
        permuted.batch = torch.zeros(permuted.num_nodes, dtype=torch.long)

        with torch.no_grad():
            original_output = model(graph)
            permuted_output = model(permuted)

        self.assertTrue(
            torch.allclose(original_output, permuted_output, atol=1e-6, rtol=1e-6)
        )

    def test_tc08_unseen_graph_topology_runs_through_checkpoint_inference(self):
        # Exercise the actual strict-schema loader and inference path, not only
        # a randomly initialized model's forward() method.
        torch.manual_seed(23)
        model = TrustLockGINV7(NODE_DIM)
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "input_dim": NODE_DIM,
            "hidden_dim": 64,
            "num_classes": len(CLASS_NAMES),
            "feature_schema": FEATURE_SCHEMA,
            "node_feature_names": list(NODE_FEATURES),
            "class_names": list(CLASS_NAMES),
        }
        events = [
            TelemetryEvent(
                session_id="tc08-unseen",
                agent_id="planner_agent",
                operation=OperationType.AGENT_MESSAGE,
                outcome=OutcomeType.SUCCESS,
                text_context="Delegate a read task.",
                metadata={"target_agent": "worker_agent_a"},
            ),
            TelemetryEvent(
                session_id="tc08-unseen",
                agent_id="worker_agent_a",
                tool_id="read_database",
                operation=OperationType.TOOL_INVOCATION,
                requested_capability="read:database",
                outcome=OutcomeType.SUCCESS,
            ),
            TelemetryEvent(
                session_id="tc08-unseen",
                agent_id="worker_agent_a",
                tool_id="read_database",
                operation=OperationType.TOOL_RESPONSE,
                requested_capability="read:database",
                outcome=OutcomeType.SUCCESS,
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "v7_test_checkpoint.pth"
            torch.save(checkpoint, checkpoint_path)
            inference = TrustLockGINInferenceV7(
                str(checkpoint_path),
                expected_sha256=file_sha256(checkpoint_path),
            )
            result = inference.predict(events)
        self.assertTrue(result["available"], result.get("reason"))
        self.assertIn(result["predicted_class"], CLASS_NAMES)
        self.assertEqual(set(result["probabilities"]), set(CLASS_NAMES))

    def test_unseen_graph_topology_is_accepted_by_model(self):
        graph = Data(
            x=torch.rand((5, NODE_DIM), dtype=torch.float32),
            edge_index=torch.tensor([[0, 1, 1, 2, 3], [1, 2, 3, 4, 4]], dtype=torch.long),
            num_nodes=5,
        )
        graph.batch = torch.zeros(5, dtype=torch.long)
        model = TrustLockGINV7(NODE_DIM)
        model.eval()
        with torch.no_grad():
            output = model(graph)
        self.assertEqual(tuple(output.shape), (1, 3))
        self.assertTrue(torch.isfinite(output).all().item())


if __name__ == "__main__":
    unittest.main()
