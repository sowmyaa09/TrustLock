
"""Load TrustLock graph dataset into PyTorch Geometric."""

import json
import torch
from torch_geometric.data import Data


def load_graph_dataset(
    dataset_path="dataset/expanded/processed/trustlock_graph_dataset.json"
):
    """Convert exported TrustLock graphs into PyG Data objects."""

    with open(dataset_path, "r", encoding="utf-8") as file:
        graph_samples = json.load(file)

    dataset = []

    for sample in graph_samples:
        x = torch.tensor(sample["x"], dtype=torch.float)

        edge_index = torch.tensor(
            sample["edge_index"], dtype=torch.long
        ).reshape(2, -1)

        edge_attr = torch.tensor(
            sample["edge_attr"], dtype=torch.float
        )

        y = torch.tensor([sample["y"]], dtype=torch.long)

        graph = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=y,
            num_nodes=sample["num_nodes"]
        )

        graph.session_id = sample["session_id"]
        graph.scenario_label = sample["scenario_label"]

        if "variation_index" not in sample:
            raise ValueError(
                "Graph sample is missing variation_index. "
                "Regenerate the clean dataset with updated metadata."
            )

        graph.variation_index = int(sample["variation_index"])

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
