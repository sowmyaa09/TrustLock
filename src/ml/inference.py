
"""Live GIN inference for TrustLock."""

from pathlib import Path

import torch
from torch_geometric.data import Data

from src.ml.gin_model import TrustLockGIN
from src.graph.builder import M2MGraphBuilder
from src.graph.exporter import GraphExporter


CLASS_NAMES = [
    "NORMAL",
    "BENIGN_DRIFT",
    "SUSPICIOUS_EXPLOITATION",
]


class TrustLockGINInference:

    def __init__(
        self,
        checkpoint_path="models/trustlock_gin_clean_v4_11d.pth"
    ):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        checkpoint_file = Path(checkpoint_path)

        if not checkpoint_file.exists():
            raise FileNotFoundError(
                f"GIN checkpoint not found: {checkpoint_file}"
            )

        checkpoint = torch.load(
            checkpoint_file,
            map_location=self.device,
            weights_only=True
        )

        required_keys = [
            "model_state_dict",
            "input_dim",
            "hidden_dim",
            "num_classes",
        ]

        missing_keys = [
            key for key in required_keys
            if key not in checkpoint
        ]

        if missing_keys:
            raise ValueError(
                f"Invalid GIN checkpoint. Missing keys: {missing_keys}"
            )

        if checkpoint["input_dim"] != 11:
            raise ValueError(
                f"Expected 11 input features, got {checkpoint['input_dim']}"
            )

        if checkpoint["num_classes"] != len(CLASS_NAMES):
            raise ValueError(
                "Checkpoint class count does not match TrustLock classes."
            )

        self.input_dim = 11

        self.model = TrustLockGIN(
            input_dim=self.input_dim,
            hidden_dim=checkpoint["hidden_dim"],
            num_classes=checkpoint["num_classes"]
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        self.checkpoint_path = str(checkpoint_file)

        self.graph_builder = M2MGraphBuilder()
        self.graph_exporter = GraphExporter()

    def predict(self, events):

        if not events:
            return self._fallback("No telemetry events available.")

        try:
            graph = self.graph_builder.build_graph(
            events,
             pre_decision_only=True
        )

            if graph.number_of_nodes() < 2:
                return self._fallback(
                    "Insufficient graph nodes for reliable GIN inference."
                )

            graph_data = self.graph_exporter.to_gin_data(
                graph,
                scenario_label="NORMAL"
            )

            if not graph_data["x"]:
                return self._fallback("Graph contains no node features.")

            if any(len(row) != 12 for row in graph_data["x"]):
                return self._fallback(
                    "Graph feature dimension mismatch. Expected 12."
                )

            # Keep the first 11 features, excluding temporal feature.
            node_features = [
                row[:self.input_dim]
                for row in graph_data["x"]
            ]

            data = Data(
                x=torch.tensor(
                    node_features,
                    dtype=torch.float
                ),
                edge_index=torch.tensor(
                    graph_data["edge_index"],
                    dtype=torch.long
                ).reshape(2, -1),
            )

            data.batch = torch.zeros(
                data.num_nodes,
                dtype=torch.long
            )

            data = data.to(self.device)

            with torch.no_grad():
                logits = self.model(data)
                probabilities = torch.softmax(logits, dim=1)[0]

            predicted_index = int(
                probabilities.argmax().item()
            )

            return {
                "available": True,
                "predicted_class": CLASS_NAMES[predicted_index],
                "class_index": predicted_index,
                "confidence": round(
                    float(probabilities[predicted_index].item()), 4
                ),
                "probabilities": {
                    name: round(float(probabilities[i].item()), 4)
                    for i, name in enumerate(CLASS_NAMES)
                },
                "device": str(self.device),
                "checkpoint": self.checkpoint_path,
            }

        except Exception as error:
            return self._fallback(
                f"GIN inference failed: {error}"
            )

    @staticmethod
    def _fallback(reason):
        return {
            "available": False,
            "predicted_class": None,
            "class_index": None,
            "confidence": 0.0,
            "probabilities": {},
            "reason": reason,
        }
