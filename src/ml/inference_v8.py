"""Hash-verified, fail-closed inference for the isolated V8 experiment."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch

from src.ml.integrity import verify_file_integrity, verify_gin_checkpoint
from src.ml.v8_features import (
    CLASS_NAMES,
    FEATURE_SCHEMA,
    INSUFFICIENT_EVIDENCE,
    NODE_DIM,
    NODE_FEATURES,
    snapshot_to_graph,
    validate_probability_map,
)
from src.ml.v8_model import TrustLockGINV8, TrustLockGINV8Hybrid

DEFAULT_CHECKPOINT = Path("models/v8/trustlock_gin_v8_policy_v2.pth")
DEFAULT_MANIFEST = Path("config/model_hashes_v8_policy_v2.json")
MIN_CONFIDENCE = 0.80
MIN_MARGIN = 0.15


class TrustLockGINInferenceV8:
    """Experimental advisory model; authorization policy remains authoritative."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
        expected_sha256: Optional[str] = None,
        manifest_path: str | Path = DEFAULT_MANIFEST,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = str(Path(checkpoint_path))
        self.checkpoint_sha256 = verify_file_integrity(
            Path(self.checkpoint_path),
            expected_sha256=expected_sha256,
            manifest_path=Path(manifest_path),
            require_hash=True,
        )
        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )
        verify_gin_checkpoint(
            checkpoint,
            expected_input_dim=NODE_DIM,
            expected_classes=CLASS_NAMES,
            expected_schema=FEATURE_SCHEMA,
            expected_features=NODE_FEATURES,
        )
        architecture = checkpoint.get("architecture", "gin")
        model_type = {
            "gin": TrustLockGINV8,
            "gin_raw_readout": TrustLockGINV8Hybrid,
        }.get(architecture)
        if model_type is None:
            raise ValueError(f"Unsupported V8 checkpoint architecture: {architecture!r}.")
        self.model = model_type(
            NODE_DIM, checkpoint["hidden_dim"], len(CLASS_NAMES)
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def predict(self, snapshot: Any) -> dict[str, Any]:
        """Return an advisory prediction or explicit abstention."""
        try:
            graph = snapshot_to_graph(snapshot)
        except (TypeError, ValueError, KeyError) as exc:
            return self._abstain(f"{type(exc).__name__}: {exc}")

        graph.batch = torch.zeros(graph.num_nodes, dtype=torch.long)
        graph = graph.to(self.device)
        with torch.no_grad():
            logits = self.model(graph)
        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1, len(CLASS_NAMES)):
            return self._abstain("V8 model returned an invalid logits shape.")
        if not torch.isfinite(logits).all().item():
            return self._abstain("V8 model returned non-finite logits.")
        probability_tensor = torch.softmax(logits, dim=1)[0]
        if not torch.isfinite(probability_tensor).all().item():
            return self._abstain("V8 model returned non-finite probabilities.")

        probabilities = validate_probability_map({
            class_name: float(probability_tensor[index].item())
            for index, class_name in enumerate(CLASS_NAMES)
        })
        ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
        predicted_class, confidence = ranked[0]
        margin = confidence - ranked[1][1]
        base = {
            "available": True,
            "model_class": predicted_class,
            "class_index": CLASS_NAMES.index(predicted_class),
            "confidence": confidence,
            "margin": margin,
            "probabilities": probabilities,
            "checkpoint": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "policy_authoritative": False,
        }
        if confidence < MIN_CONFIDENCE or margin < MIN_MARGIN:
            return {
                **base,
                "status": "abstain",
                "predicted_class": INSUFFICIENT_EVIDENCE,
                "recommendation": "DENY_OR_REQUIRE_POLICY_REVIEW",
                "reason": "Prediction did not meet the fixed confidence and margin requirements.",
            }
        recommendation = (
            "EXISTING_POLICY_ENGINE_MUST_DECIDE"
            if predicted_class == "AUTHORIZED"
            else "DENY_OR_REQUIRE_POLICY_REVIEW"
        )
        return {
            **base,
            "status": "advisory",
            "predicted_class": predicted_class,
            "recommendation": recommendation,
        }

    @staticmethod
    def _abstain(reason: str) -> dict[str, Any]:
        return {
            "available": False,
            "status": "abstain",
            "predicted_class": INSUFFICIENT_EVIDENCE,
            "model_class": None,
            "class_index": None,
            "confidence": 0.0,
            "margin": 0.0,
            "probabilities": {},
            "recommendation": "DENY_OR_REQUIRE_POLICY_REVIEW",
            "policy_authoritative": False,
            "reason": reason,
        }
