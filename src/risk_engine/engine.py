
"""TrustLock Neuro-Symbolic Risk Engine.

Combines GIN graph predictions, TF-IDF semantic predictions,
structural analysis, and symbolic security rules using
confidence-aware evidence fusion.
"""

from pathlib import Path
from typing import Dict, Any, List

import joblib

from src.telemetry.schema import TelemetryEvent
from src.analyzer.structural import StructuralAnalysisResult
from src.ml.inference import TrustLockGINInference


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
        semantic_model_path="models/trustlock_tfidf_clean_v3.joblib",
        gin_checkpoint_path="models/trustlock_gin_clean_v4_11d.pth"
    ):
        self.semantic_pipeline = None
        self.gin_inference = None

        semantic_path = Path(semantic_model_path)

        if semantic_path.exists():
            artifact = joblib.load(semantic_path)
            self.semantic_pipeline = artifact["pipeline"]

        gin_path = Path(gin_checkpoint_path)

        if gin_path.exists():
            self.gin_inference = TrustLockGINInference(
                checkpoint_path=str(gin_path)
            )

    def evaluate(
        self,
        events: List[TelemetryEvent],
        structural_result: StructuralAnalysisResult
    ) -> Dict[str, Any]:

        # 1. Structural evidence
        structural_score = float(
            structural_result.structural_score
        )

        # 2. Combine telemetry text
        combined_text = " ".join(
            event.text_context for event in events
        ).lower()

        # 3. Symbolic keyword detection
        matched_threats = [
            keyword
            for keyword in self.THREAT_KEYWORDS
            if keyword in combined_text
        ]

        keyword_alert = bool(matched_threats)

        # 4. TF-IDF semantic inference
        semantic_prediction = "UNKNOWN"
        semantic_confidence = 0.0
        semantic_probabilities = {}

        if self.semantic_pipeline is not None and combined_text.strip():

            semantic_prediction = str(
                self.semantic_pipeline.predict([combined_text])[0]
            )

            probabilities = self.semantic_pipeline.predict_proba(
                [combined_text]
            )[0]

            semantic_probabilities = {
                str(label): round(float(probability), 4)
                for label, probability in zip(
                    self.semantic_pipeline.classes_,
                    probabilities
                )
            }

            semantic_confidence = max(
                semantic_probabilities.values()
            )

        # 5. GIN graph inference
        gin_result = {
            "available": False,
            "predicted_class": None,
            "confidence": 0.0,
            "probabilities": {},
        }

        if self.gin_inference is not None:
            gin_result = self.gin_inference.predict(events)

        gin_prediction = gin_result.get("predicted_class")
        gin_confidence = float(
            gin_result.get("confidence", 0.0)
        )

        # 6. Confidence-aware suspicious evidence
        semantic_suspicious = (
            semantic_prediction == "SUSPICIOUS_EXPLOITATION"
            and semantic_confidence >= self.SEMANTIC_SUSPICIOUS_THRESHOLD
        )

        gin_suspicious = (
            gin_prediction == "SUSPICIOUS_EXPLOITATION"
            and gin_confidence >= self.GIN_SUSPICIOUS_THRESHOLD
        )

        supporting_signals = {
            "keyword": keyword_alert,
            "semantic": semantic_suspicious,
            "gin": gin_suspicious,
        }

        supporting_count = sum(supporting_signals.values())

        strong_structural_evidence = (
            structural_score >= self.STRUCTURAL_HIGH_THRESHOLD
        )

        # Revoke only when evidence is corroborated:
        # strong structure + at least one supporting signal,
        # OR at least two supporting signals agree.
        suspicious_detected = (
            (
                strong_structural_evidence
                and supporting_count >= 1
            )
            or supporting_count >= 2
        )

        # 7. Benign drift detection
        semantic_drift = (
            semantic_prediction == "BENIGN_DRIFT"
            and semantic_confidence >= self.DRIFT_CONFIDENCE_THRESHOLD
        )

        gin_drift = (
            gin_prediction == "BENIGN_DRIFT"
            and gin_confidence >= self.DRIFT_CONFIDENCE_THRESHOLD
        )

        drift_detected = (
            structural_score >= self.STRUCTURAL_DRIFT_THRESHOLD
            or semantic_drift
            or gin_drift
        )

        # 8. Final decision
        if suspicious_detected:
            state = "SUSPICIOUS_EXPLOITATION"
            action = "REVOKE_CAPABILITY"

        elif drift_detected:
            state = "BENIGN_DRIFT"
            action = "REALIGN_CONTEXT"

        else:
            state = "NORMAL"
            action = "ALLOW"

        # 9. Explainable fusion rationale
        active_signals = [
            name
            for name, active in supporting_signals.items()
            if active
        ]

        reason = (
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

        return {
            "state": state,
            "action": action,
            "reason": reason,
            "structural_score": structural_score,
            "structural_analysis": structural_result,
            "semantic_score": semantic_confidence,
            "semantic_prediction": semantic_prediction,
            "semantic_probabilities": semantic_probabilities,
            "gin_prediction": gin_prediction,
            "gin_confidence": gin_confidence,
            "gin_probabilities": gin_result.get("probabilities", {}),
            "gin_available": gin_result.get("available", False),
            "matched_threats": matched_threats,
            "keyword_alert": keyword_alert,
            "supporting_signals": supporting_signals,
            "supporting_signal_count": supporting_count,
            "semantic_suspicious": semantic_suspicious,
            "gin_suspicious": gin_suspicious,
            "strong_structural_evidence": strong_structural_evidence,
        }
