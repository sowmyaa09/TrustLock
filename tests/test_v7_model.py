"""Shape and finite-output tests for the isolated V7 GIN architecture."""
import unittest
import torch
from torch_geometric.data import Data
from src.ml.v7_features import NODE_DIM
from src.ml.v7_model import TrustLockGINV7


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

        self.assertTrue(torch.allclose(
            original_output, permuted_output, atol=1e-6, rtol=1e-6
        ))

    def test_unseen_graph_topology_is_accepted_by_model(self):
        # Five nodes and a topology not tied to any generated family ID.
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
