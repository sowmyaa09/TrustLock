"""Dedicated V6 runtime adapter for the historical V6 checkpoint."""
from typing import Optional

from src.ml.inference_v5 import TrustLockGINInferenceV5


class TrustLockGINInferenceV6(TrustLockGINInferenceV5):
    """Load V6 weights with their recorded shared V5 feature/model schema."""

    def __init__(
        self,
        checkpoint_path="models/trustlock_gin_clean_v6.pth",
        expected_sha256: Optional[str] = None,
    ):
        super().__init__(checkpoint_path, expected_sha256)
