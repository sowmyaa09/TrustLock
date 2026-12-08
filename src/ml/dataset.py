"""Load TrustLock graph dataset into PyTorch Geometric."""

import json
import torch
from torch_geometric.data import Data


def load_graph_dataset(
    dataset_path="dataset/clean_v4/processed/trustlock_graph_dataset.json"
):
    """Convert exported TrustLock graphs into PyG Data objects."""

    with open(dataset_path, "r", encoding="utf-8") as file:
        graph_samples = json.load(file)

    dataset = []

    for index, sample in enumerate(graph_samples):

        x = torch.tensor(sample["x"], dtype=torch.float)

        if x.ndim != 2 or x.size(1) != 12:
            raise ValueError(
                f"Graph {index}: expected 12 node features."
            )

        edge_index = torch.tensor(
            sample["edge_index"], dtype=torch.long
        ).reshape(2, -1)

        edge_attr = torch.tensor(
            sample["edge_attr"], dtype=torch.float
        )

        if edge_attr.numel() == 0:
            edge_attr = torch.empty((0, 4), dtype=torch.float)

        if edge_attr.ndim != 2 or edge_attr.size(1) != 4:
            raise ValueError(
                f"Graph {index}: expected 4 edge features."
            )

        if edge_index.size(1) != edge_attr.size(0):
            raise ValueError(
                f"Graph {index}: edge index and edge attributes mismatch."
            )

        y = torch.tensor([sample["y"]], dtype=torch.long)

        if "variation_index" not in sample:
            raise ValueError(
                f"Graph {index}: missing variation_index."
            )

        graph = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=y,
            num_nodes=sample["num_nodes"],
        )

        graph.session_id = sample["session_id"]
        graph.scenario_label = sample["scenario_label"]
        graph.variation_index = int(sample["variation_index"])
        graph.graph_snapshot = sample.get("graph_snapshot", "UNKNOWN")

        dataset.append(graph)

    return dataset


if __name__ == "__main__":

    graphs = load_graph_dataset()

    print("Total graphs:", len(graphs))
    print("First graph:", graphs[0])
    print("Node features:", graphs[0].x.shape)
    print("Edge index:", graphs[0].edge_index.shape)
    print("Edge features:", graphs[0].edge_attr.shape)
    print("Label:", graphs[0].y)
    print("Variation:", graphs[0].variation_index)
