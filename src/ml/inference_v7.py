"""Strict-schema V7 inference, isolated from V5 and legacy loaders."""
from pathlib import Path
import torch
from src.ml.v7_features import CLASS_NAMES, FEATURE_SCHEMA, NODE_FEATURES, NODE_DIM, events_to_graph
from src.ml.v7_model import TrustLockGINV7


class TrustLockGINInferenceV7:
    def __init__(self, checkpoint_path="models/trustlock_gin_clean_v7.pth"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = str(Path(checkpoint_path))
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        if (checkpoint.get("feature_schema") != FEATURE_SCHEMA or
            tuple(checkpoint.get("node_feature_names", ())) != NODE_FEATURES or
            tuple(checkpoint.get("class_names", ())) != CLASS_NAMES or
            checkpoint.get("input_dim") != NODE_DIM or
            checkpoint.get("num_classes") != len(CLASS_NAMES)):
            raise ValueError("Incompatible V7 checkpoint or feature ordering.")
        self.model = TrustLockGINV7(NODE_DIM, checkpoint["hidden_dim"],
                                    len(CLASS_NAMES)).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def predict(self, events):
        try:
            graph, _ = events_to_graph(events)
            if graph.num_nodes < 2:
                return self._fallback("Insufficient pre-decision graph nodes.")
            graph.batch = torch.zeros(graph.num_nodes, dtype=torch.long)
            graph = graph.to(self.device)
            with torch.no_grad():
                probabilities = torch.softmax(self.model(graph), dim=1)[0]
            index = int(probabilities.argmax().item())
            return {
                "available": True, "predicted_class": CLASS_NAMES[index],
                "class_index": index, "confidence": round(float(probabilities[index]), 4),
                "probabilities": {name: round(float(probabilities[i]), 4)
                                  for i, name in enumerate(CLASS_NAMES)},
                "device": str(self.device), "checkpoint": self.checkpoint_path,
            }
        except Exception as exc:
            return self._fallback(f"{type(exc).__name__}: {exc}")

    @staticmethod
    def _fallback(reason):
        return {"available": False, "predicted_class": None, "class_index": None,
                "confidence": 0.0, "probabilities": {}, "reason": reason}
