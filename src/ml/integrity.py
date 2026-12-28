"""Model checkpoint and artifact integrity verification helpers."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "config" / "model_hashes.json"


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_hash_manifest(manifest_path: Optional[Path] = None) -> Dict[str, str]:
    path = Path(manifest_path) if manifest_path else DEFAULT_MANIFEST_PATH
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Model hash manifest must be a JSON object.")
    return {str(k).replace("\\", "/"): str(v).lower() for k, v in data.items()}


def verify_file_integrity(
    path: Path,
    expected_sha256: Optional[str] = None,
    manifest_path: Optional[Path] = None,
    require_hash: bool = False,
) -> str:
    """Verify file existence and SHA-256 integrity before loading.

    If `expected_sha256` is provided, it is always enforced. Otherwise, if the
    file matches an entry in `config/model_hashes.json`, that hash is enforced.
    `require_hash` or `TRUSTLOCK_VERIFY_MODEL_HASHES=1` rejects files without
    an explicit or manifest-registered hash.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Model artifact missing or not a file: {target}")

    actual = file_sha256(target)

    expected = expected_sha256.lower() if expected_sha256 else None
    if expected is None:
        manifest = load_hash_manifest(manifest_path)
        try:
            rel_key = target.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            rel_key = target.as_posix().lstrip("./")
        expected = manifest.get(rel_key)

    require_all = os.getenv("TRUSTLOCK_VERIFY_MODEL_HASHES", "0") == "1"
    if expected is None and (require_hash or require_all):
        raise ValueError(f"No verified SHA-256 hash registered for: {target}")

    if expected is not None and actual != expected:
        raise ValueError(
            f"Checkpoint integrity verification failed for {target}: "
            f"expected sha256={expected}, got {actual}"
        )

    return actual


def verify_state_dict_tensors(state_dict: Any) -> None:
    """Ensure checkpoint weights exist and contain only finite numbers."""
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Checkpoint model_state_dict must be a non-empty dictionary.")
    for name, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"State dict entry {name!r} is not a Tensor.")
        if tensor.is_floating_point() and not torch.isfinite(tensor).all().item():
            raise ValueError(f"State dict tensor {name!r} contains NaN or Inf values.")


def verify_gin_checkpoint(
    checkpoint: Any,
    expected_input_dim: int,
    expected_classes: Iterable[str],
    expected_schema: Optional[str] = None,
    expected_features: Optional[Iterable[str]] = None,
) -> None:
    """Validate structure, schema, dimensions, and weight finiteness of a GIN checkpoint."""
    if not isinstance(checkpoint, dict):
        raise ValueError("GIN checkpoint payload must be a dictionary.")

    expected_classes = tuple(expected_classes)
    required_keys = ("model_state_dict", "input_dim", "hidden_dim", "num_classes")
    missing = [k for k in required_keys if k not in checkpoint]
    if missing:
        raise ValueError(f"Invalid GIN checkpoint. Missing keys: {missing}")

    if expected_schema is not None and checkpoint.get("feature_schema") != expected_schema:
        raise ValueError(
            f"Feature schema mismatch: expected {expected_schema!r}, "
            f"got {checkpoint.get('feature_schema')!r}"
        )

    if expected_features is not None:
        if tuple(checkpoint.get("node_feature_names", ())) != tuple(expected_features):
            raise ValueError("Incompatible GIN node feature ordering.")

    checkpoint_classes = checkpoint.get("class_names")
    if checkpoint_classes is None:
        raise ValueError("Checkpoint is missing class_names metadata.")
    if tuple(checkpoint_classes) != expected_classes:
        raise ValueError("Checkpoint class_names mismatch.")

    if checkpoint.get("input_dim") != expected_input_dim:
        raise ValueError(
            f"Expected input_dim={expected_input_dim}, got {checkpoint.get('input_dim')}"
        )

    if checkpoint.get("num_classes") != len(expected_classes):
        raise ValueError("Checkpoint class count mismatch.")

    hidden_dim = checkpoint.get("hidden_dim")
    if not isinstance(hidden_dim, int) or hidden_dim <= 0:
        raise ValueError(f"Invalid hidden_dim in checkpoint: {hidden_dim!r}")

    verify_state_dict_tensors(checkpoint["model_state_dict"])


def verify_semantic_artifact(
    artifact: Any,
    expected_classes: Iterable[str],
) -> Any:
    """Validate structure and interface of a TF-IDF semantic artifact."""
    if not isinstance(artifact, dict):
        raise ValueError("Semantic model artifact must be a dictionary.")

    pipeline = artifact.get("pipeline")
    if pipeline is None:
        raise ValueError("Semantic artifact missing 'pipeline'.")

    if not hasattr(pipeline, "predict") or not hasattr(pipeline, "predict_proba"):
        raise ValueError("Semantic pipeline missing predict/predict_proba methods.")

    classes = tuple(str(c) for c in getattr(pipeline, "classes_", ()))
    expected = set(expected_classes)
    if not classes or set(classes) != expected:
        raise ValueError(
            f"Semantic pipeline classes mismatch: expected {sorted(expected)}, got {list(classes)}"
        )

    if "class_names" in artifact and set(artifact["class_names"]) != expected:
        raise ValueError("Semantic artifact class_names metadata mismatch.")

    return pipeline
