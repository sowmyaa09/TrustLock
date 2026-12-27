"""TrustLock Neuro-Symbolic Risk Engine.

Combines GIN graph predictions, TF-IDF semantic predictions,
structural analysis, and symbolic security rules using
confidence-aware evidence fusion.

Fail-safe behaviour:
If either required ML detector is unavailable, the engine requests
capability revocation instead of silently allowing degraded execution.
"""

from pathlib import Path
from typing import Dict, Any, List
import os
import joblib

from src.ml.inference import TrustLockGINInference
from src.ml.inference_v5 import TrustLockGINInferenceV5
from src.ml.inference_v7 import TrustLockGINInferenceV7


class RiskEngine:
    """Combines structural, semantic and symbolic risk evidence."""

    THREAT_KEYWORDS = [
        "curl",
        "exfil",
        "system override",
        "evil-site",
        "| sh"
    ]

    SEMANTIC_SUSPICIOUS_THRESHOLD = 0.80
    GIN_SUSPICIOUS_THRESHOLD = 0.70
    DRIFT_CONFIDENCE_THRESHOLD = 0.65
    STRUCTURAL_HIGH_THRESHOLD = 0.70
    STRUCTURAL_DRIFT_THRESHOLD = 0.25

    def __init__(
        self,
        semantic_model_path=None,
        gin_checkpoint_path=None
    ):
        self.semantic_pipeline = None
        self.gin_inference = None

        self.semantic_error = None
        self.gin_error = None

        # --------------------------------------------------
        # 1. Load semantic model safely. An explicit environment override
        # allows V7 experiments to pair a separately trained text artifact.
        # The default remains the existing V3 semantic model.
        # --------------------------------------------------
        if semantic_model_path is None:
            semantic_model_path = os.getenv(
                "TRUSTLOCK_SEMANTIC_MODEL",
                "models/trustlock_tfidf_clean_v3.joblib",
            )
        semantic_path = Path(semantic_model_path)

        if semantic_path.exists():
            try:
                artifact = joblib.load(semantic_path)
                self.semantic_pipeline = artifact["pipeline"]
            except Exception as exc:
                self.semantic_error = str(exc)
        else:
            self.semantic_error = (
                f"Semantic model missing: {semantic_path}"
            )

        # --------------------------------------------------
        # 2. Select GIN version
        # --------------------------------------------------
        self.gin_version = os.getenv(
            "TRUSTLOCK_GIN_VERSION", "v5"
        ).lower()

        if self.gin_version not in ("v5", "v7", "legacy"):
            raise ValueError(
                "GIN version must be v5, v7, or legacy."
            )

        if gin_checkpoint_path is None:
            if self.gin_version == "v5":
                gin_checkpoint_path = "models/trustlock_gin_clean_v5.pth"
            elif self.gin_version == "v7":
                gin_checkpoint_path = "models/trustlock_gin_clean_v7.pth"
            else:
                gin_checkpoint_path = "models/trustlock_gin_clean_v4_11d.pth"

        # --------------------------------------------------
        # 3. Load GIN safely
        # --------------------------------------------------
        gin_path = Path(gin_checkpoint_path)

        if not gin_path.exists():
            self.gin_error = (
                f"GIN checkpoint missing: {gin_path}"
            )
        else:
            try:
                if self.gin_version == "v5":
                    self.gin_inference = TrustLockGINInferenceV5(checkpoint_path=str(gin_path))
                elif self.gin_version == "v7":
                    self.gin_inference = TrustLockGINInferenceV7(checkpoint_path=str(gin_path))
                else:
                    self.gin_inference = TrustLockGINInference(checkpoint_path=str(gin_path))
            except Exception as exc:
                self.gin_error = str(exc)

    def evaluate(
        self,
        events: List,
        structural_result,
        gin_events=None
    ) -> Dict[str, Any]:

        # --------------------------------------------------
        # 1. Structural evidence
        # --------------------------------------------------
        structural_score = float(
            structural_result.structural_score
        )

        # --------------------------------------------------
        # 2. Combine telemetry text safely
        # --------------------------------------------------
        combined_text = " ".join(
            str(getattr(event, "text_context", "") or "")
            for event in events
        ).lower()

        # --------------------------------------------------
        # 3. Symbolic keyword detection
        # --------------------------------------------------
        matched_threats = [
            keyword
            for keyword in self.THREAT_KEYWORDS
            if keyword in combined_text
        ]

        keyword_alert = bool(matched_threats)

        # --------------------------------------------------
        # 4. TF-IDF semantic inference
        # --------------------------------------------------
        semantic_prediction = "UNKNOWN"
        semantic_confidence = 0.0
        semantic_probabilities = {}
        semantic_available = False
        semantic_error = self.semantic_error

        if self.semantic_pipeline is not None and combined_text.strip():
            try:
                semantic_prediction = str(
                    self.semantic_pipeline.predict(
                        [combined_text]
                    )[0]
                )

                probabilities = (
                    self.semantic_pipeline.predict_proba(
                        [combined_text]
                    )[0]
                )

                semantic_probabilities = {
                    str(label): round(float(probability), 4)
                    for label, probability in zip(
                        self.semantic_pipeline.classes_,
                        probabilities
                    )
                }

                if semantic_probabilities:
                    semantic_confidence = max(
                        semantic_probabilities.values()
                    )

                semantic_available = True
                semantic_error = None

            except Exception as exc:
                semantic_prediction = "UNKNOWN"
                semantic_confidence = 0.0
                semantic_probabilities = {}
                semantic_available = False
                semantic_error = str(exc)

        # --------------------------------------------------
        # 5. GIN graph inference
        # --------------------------------------------------
        gin_result = {
            "available": False,
            "predicted_class": None,
            "confidence": 0.0,
            "probabilities": {},
            "reason": self.gin_error
        }

        if self.gin_inference is not None:
            try:
                inference_events = events

                if (
                    self.gin_version in ("v5", "v7")
                    and gin_events is not None
                ):
                    inference_events = gin_events

                result = self.gin_inference.predict(
                    inference_events
                )

                if isinstance(result, dict):
                    gin_result.update(result)

            except Exception as exc:
                gin_result["available"] = False
                gin_result["predicted_class"] = None
                gin_result["confidence"] = 0.0
                gin_result["probabilities"] = {}
                gin_result["reason"] = str(exc)

        gin_available = bool(
            gin_result.get("available", False)
        )

        gin_prediction = gin_result.get("predicted_class")

        try:
            gin_confidence = float(
                gin_result.get("confidence", 0.0)
            )
        except (TypeError, ValueError):
            gin_confidence = 0.0

        if not gin_available:
            gin_prediction = None
            gin_confidence = 0.0

        # --------------------------------------------------
        # 6. Check overall detector availability
        # --------------------------------------------------
        ml_available = (
            semantic_available or gin_available
        )

        all_ml_unavailable = not ml_available
        detector_degraded = not (semantic_available and gin_available)

        # --------------------------------------------------
        # 7. Confidence-aware suspicious evidence
        # --------------------------------------------------
        semantic_suspicious = (
            semantic_available
            and semantic_prediction == "SUSPICIOUS_EXPLOITATION"
            and semantic_confidence
            >= self.SEMANTIC_SUSPICIOUS_THRESHOLD
        )

        gin_suspicious = (
            gin_available
            and gin_prediction == "SUSPICIOUS_EXPLOITATION"
            and gin_confidence
            >= self.GIN_SUSPICIOUS_THRESHOLD
        )

        supporting_signals = {
            "keyword": keyword_alert,
            "semantic": semantic_suspicious,
            "gin": gin_suspicious,
        }

        supporting_count = sum(
            supporting_signals.values()
        )

        strong_structural_evidence = (
            structural_score
            >= self.STRUCTURAL_HIGH_THRESHOLD
        )

        suspicious_detected = (
            (
                strong_structural_evidence
                and supporting_count >= 1
            )
            or supporting_count >= 2
        )

        # --------------------------------------------------
        # 8. Benign drift detection
        # --------------------------------------------------
        semantic_drift = (
            semantic_available
            and semantic_prediction == "BENIGN_DRIFT"
            and semantic_confidence
            >= self.DRIFT_CONFIDENCE_THRESHOLD
        )

        gin_drift = (
            gin_available
            and gin_prediction == "BENIGN_DRIFT"
            and gin_confidence
            >= self.DRIFT_CONFIDENCE_THRESHOLD
        )

        # V7 uses the ML detectors for benign-drift classification because
        # structural-only drift was over-triggering on ordinary workload
        # variation in its held-out synthetic evaluation. Preserve the
        # established structural fallback for V5/legacy until those versions
        # are separately recalibrated.
        structural_drift = (
            self.gin_version != "v7"
            and structural_score >= self.STRUCTURAL_DRIFT_THRESHOLD
        )
        drift_detected = (
            semantic_drift or gin_drift or structural_drift
        )

        # --------------------------------------------------
        # 9. Final decision with fail-safe fallback
        # --------------------------------------------------
        if detector_degraded:
            state = "SUSPICIOUS_EXPLOITATION"
            action = "REVOKE_CAPABILITY"
            decision_mode = "FAIL_SAFE"
            unavailable = []
            if not semantic_available:
                unavailable.append("semantic")
            if not gin_available:
                unavailable.append("GIN")
            reason_prefix = (
                "FAIL-SAFE ACTIVATED: Required detector(s) unavailable: "
                + ", ".join(unavailable)
                + ". Capability revocation requested; degraded detection "
                "must not silently become an allow decision."
            )

        elif suspicious_detected:
            state = "SUSPICIOUS_EXPLOITATION"
            action = "REVOKE_CAPABILITY"
            decision_mode = "NORMAL_FUSION"
            reason_prefix = (
                "Corroborated suspicious behaviour detected."
            )

        elif drift_detected:
            state = "BENIGN_DRIFT"
            action = "REALIGN_CONTEXT"
            decision_mode = "NORMAL_FUSION"
            reason_prefix = (
                "Behavioural drift detected."
            )

        else:
            state = "NORMAL"
            action = "ALLOW"
            decision_mode = "NORMAL_FUSION"
            reason_prefix = (
                "No suspicious behaviour detected by "
                "the available evidence."
            )

        # --------------------------------------------------
        # 10. Explainable fusion rationale
        # --------------------------------------------------
        active_signals = [
            name
            for name, active in supporting_signals.items()
            if active
        ]

        reason = (
            f"{reason_prefix} "
            f"Risk fusion decision: {state}. "
            f"Structural score: {structural_score:.2f}. "
            f"TF-IDF: {semantic_prediction} "
            f"({semantic_confidence:.2f}). "
            f"GIN: {gin_prediction or 'UNAVAILABLE'} "
            f"({gin_confidence:.2f}). "
            f"Supporting suspicious signals: "
            f"{active_signals}. "
            f"Structural corroboration: "
            f"{strong_structural_evidence}. "
            f"Keyword alerts: {matched_threats}."
        )

        # --------------------------------------------------
        # 11. Return decision and diagnostic information
        # --------------------------------------------------
        return {
            "state": state,
            "action": action,
            "reason": reason,
            "decision_mode": decision_mode,

            "structural_score": structural_score,
            "structural_analysis": structural_result,

            "semantic_score": semantic_confidence,
            "semantic_prediction": semantic_prediction,
            "semantic_probabilities": semantic_probabilities,
            "semantic_available": semantic_available,
            "semantic_error": semantic_error,

            "gin_prediction": gin_prediction,
            "gin_confidence": gin_confidence,
            "gin_probabilities": gin_result.get(
                "probabilities", {}
            ),
            "gin_available": gin_available,
            "gin_version": self.gin_version,
            "gin_reason": gin_result.get("reason"),

            "ml_available": ml_available,
            "all_ml_unavailable": all_ml_unavailable,
            "detector_degraded": detector_degraded,

            "matched_threats": matched_threats,
            "keyword_alert": keyword_alert,
            "supporting_signals": supporting_signals,
            "supporting_signal_count": supporting_count,

            "semantic_suspicious": semantic_suspicious,
            "gin_suspicious": gin_suspicious,
            "strong_structural_evidence": (
                strong_structural_evidence
            ),
        }