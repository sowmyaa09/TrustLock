"""TrustLock Neuro-Symbolic Risk Engine.

Combines GIN graph predictions, TF-IDF semantic predictions,
structural analysis, and symbolic security rules using
confidence-aware evidence fusion.

Fail-safe behaviour:
- If either required ML detector is unavailable, or if telemetry /
  structural inputs are malformed or non-finite, the engine enters
  FAIL_SAFE and requests capability revocation instead of silently
  allowing degraded execution.
- Hard policy denials observed in telemetry cannot be overridden by
  ML NORMAL predictions.
"""

import math
import os
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
from pydantic import ValidationError

from src.authorization.policy import AuthorizationManager
from src.ml.inference import TrustLockGINInference
from src.ml.inference_v5 import TrustLockGINInferenceV5
from src.ml.inference_v6 import TrustLockGINInferenceV6
from src.ml.inference_v7 import TrustLockGINInferenceV7
from src.ml.integrity import verify_file_integrity, verify_semantic_artifact
from src.telemetry.schema import TelemetryEvent, validate_telemetry_event


CLASS_NAMES = ("NORMAL", "BENIGN_DRIFT", "SUSPICIOUS_EXPLOITATION")


def _enum_str(value: Any) -> str:
    return str(getattr(value, "value", value) or "")


class RiskEngine:
    """Combines structural, semantic and symbolic risk evidence."""

    THREAT_KEYWORDS = [
        "curl",
        "exfil",
        "system override",
        "evil-site",
        "| sh",
    ]

    SEMANTIC_SUSPICIOUS_THRESHOLD = 0.80
    GIN_SUSPICIOUS_THRESHOLD = 0.70
    DRIFT_CONFIDENCE_THRESHOLD = 0.65
    STRUCTURAL_HIGH_THRESHOLD = 0.70
    STRUCTURAL_DRIFT_THRESHOLD = 0.25

    def __init__(
        self,
        semantic_model_path: Optional[str] = None,
        gin_checkpoint_path: Optional[str] = None,
        semantic_sha256: Optional[str] = None,
        gin_sha256: Optional[str] = None,
    ):
        self.semantic_pipeline = None
        self.gin_inference = None

        self.semantic_error: Optional[str] = None
        self.gin_error: Optional[str] = None
        self.semantic_sha256: Optional[str] = None
        self.gin_sha256: Optional[str] = None

        try:
            self.authorization: Optional[AuthorizationManager] = AuthorizationManager()
        except Exception:
            self.authorization = None

        # --------------------------------------------------
        # 1. Load semantic model safely with integrity verification.
        # --------------------------------------------------
        if semantic_model_path is None:
            semantic_model_path = os.getenv(
                "TRUSTLOCK_SEMANTIC_MODEL",
                "models/trustlock_tfidf_clean_v3.joblib",
            )
        semantic_path = Path(semantic_model_path)

        if not semantic_path.exists():
            self.semantic_error = f"Semantic model missing: {semantic_path}"
        else:
            try:
                self.semantic_sha256 = verify_file_integrity(
                    semantic_path,
                    expected_sha256=semantic_sha256,
                    require_hash=True,
                )
                artifact = joblib.load(semantic_path)
                self.semantic_pipeline = verify_semantic_artifact(
                    artifact, expected_classes=CLASS_NAMES
                )
            except Exception as exc:
                self.semantic_pipeline = None
                self.semantic_error = str(exc)

        # --------------------------------------------------
        # 2. Select GIN version
        # --------------------------------------------------
        self.gin_version = os.getenv("TRUSTLOCK_GIN_VERSION", "v5").lower()

        if self.gin_version not in ("v5", "v6", "v7", "legacy"):
            raise ValueError("GIN version must be v5, v6, v7, or legacy.")

        if gin_checkpoint_path is None:
            if self.gin_version == "v5":
                gin_checkpoint_path = "models/trustlock_gin_clean_v5.pth"
            elif self.gin_version == "v6":
                gin_checkpoint_path = "models/trustlock_gin_clean_v6.pth"
            elif self.gin_version == "v7":
                gin_checkpoint_path = "models/trustlock_gin_clean_v7.pth"
            else:
                gin_checkpoint_path = "models/trustlock_gin_clean_v4_11d.pth"

        # --------------------------------------------------
        # 3. Load GIN safely with integrity verification.
        # --------------------------------------------------
        gin_path = Path(gin_checkpoint_path)

        if not gin_path.exists():
            self.gin_error = f"GIN checkpoint missing: {gin_path}"
        else:
            try:
                if self.gin_version == "v5":
                    self.gin_inference = TrustLockGINInferenceV5(
                        checkpoint_path=str(gin_path),
                        expected_sha256=gin_sha256,
                    )
                elif self.gin_version == "v6":
                    self.gin_inference = TrustLockGINInferenceV6(
                        checkpoint_path=str(gin_path),
                        expected_sha256=gin_sha256,
                    )
                elif self.gin_version == "v7":
                    self.gin_inference = TrustLockGINInferenceV7(
                        checkpoint_path=str(gin_path),
                        expected_sha256=gin_sha256,
                    )
                else:
                    self.gin_inference = TrustLockGINInference(
                        checkpoint_path=str(gin_path),
                        expected_sha256=gin_sha256,
                    )
                self.gin_sha256 = getattr(self.gin_inference, "checkpoint_sha256", None)
            except Exception as exc:
                self.gin_inference = None
                self.gin_error = str(exc)

    def _get_authorization(self) -> Optional[AuthorizationManager]:
        auth = getattr(self, "authorization", None)
        if auth is None:
            try:
                auth = AuthorizationManager()
                self.authorization = auth
            except Exception:
                auth = None
        return auth

    def _detect_hard_policy_denial(self, events: List[Any]) -> List[str]:
        """Identify hard policy denials or unauthorized tool attempts in telemetry."""
        reasons: List[str] = []
        auth = self._get_authorization()

        for event in events:
            op = _enum_str(getattr(event, "operation", ""))
            outcome = _enum_str(getattr(event, "outcome", ""))
            granted = getattr(event, "granted_capability", True)
            agent_id = getattr(event, "agent_id", None)
            tool_id = getattr(event, "tool_id", None)
            metadata = getattr(event, "metadata", None) or {}

            if op == "POLICY_ENFORCEMENT" and outcome == "BLOCKED":
                reasons.append("Telemetry records POLICY_ENFORCEMENT BLOCKED.")
            elif op == "TOOL_INVOCATION":
                if outcome == "BLOCKED" or granted is False:
                    reasons.append(
                        f"Blocked tool invocation recorded ({agent_id} -> {tool_id})."
                    )
                elif auth is not None and agent_id and tool_id:
                    if not auth.is_authorized(agent_id, tool_id):
                        reasons.append(
                            f"Unauthorized tool invocation recorded ({agent_id} -> {tool_id})."
                        )
            elif op == "AGENT_MESSAGE" and metadata.get("delegation_authorized") is False:
                reasons.append(f"Blocked unauthorized delegation by {agent_id}.")

        return reasons

    @staticmethod
    def _validate_events(
        events: Any,
        expected_session_id: Optional[str] = None,
    ) -> Optional[str]:
        if not isinstance(events, (list, tuple)) or not events:
            return "Malformed or empty telemetry event sequence."
        session_id = expected_session_id
        for idx, event in enumerate(events):
            try:
                validate_telemetry_event(event)
            except (ValidationError, TypeError, ValueError) as exc:
                return f"Invalid telemetry event at index {idx}: {exc}"
            if session_id is None:
                session_id = event.session_id
            elif event.session_id != session_id:
                return f"Mixed session IDs in telemetry event sequence at index {idx}."
        return None

    @staticmethod
    def _validate_inputs(events: Any, structural_result: Any) -> Optional[str]:
        event_error = RiskEngine._validate_events(events)
        if event_error is not None:
            return event_error
        if structural_result is None or not hasattr(structural_result, "structural_score"):
            return "Missing structural_result or structural_score."
        raw_score = getattr(structural_result, "structural_score")
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            return f"Invalid structural_score type: {type(raw_score).__name__}."
        try:
            score = float(raw_score)
        except (OverflowError, TypeError, ValueError):
            return "Invalid structural_score numeric value."
        if not math.isfinite(score) or score < 0.0 or score > 1.0:
            return "Out-of-range or non-finite structural_score."
        return None

    def _malformed_fail_safe(self, input_error: str, structural_result: Any = None) -> Dict[str, Any]:
        reason = (
            f"FAIL-SAFE ACTIVATED: Malformed telemetry or score input rejected "
            f"({input_error}). Capability revocation requested."
        )
        return {
            "state": "SUSPICIOUS_EXPLOITATION",
            "action": "REVOKE_CAPABILITY",
            "reason": reason,
            "decision_mode": "FAIL_SAFE",
            "malformed_input": True,
            "input_error": input_error,
            "hard_policy_denial": False,
            "hard_policy_reasons": [],
            "structural_score": None,
            "structural_analysis": structural_result,
            "semantic_score": 0.0,
            "semantic_prediction": "UNKNOWN",
            "semantic_probabilities": {},
            "semantic_available": False,
            "semantic_error": self.semantic_error,
            "semantic_sha256": getattr(self, "semantic_sha256", None),
            "gin_prediction": None,
            "gin_confidence": 0.0,
            "gin_probabilities": {},
            "gin_available": False,
            "gin_version": getattr(self, "gin_version", "v5"),
            "gin_reason": self.gin_error,
            "gin_sha256": getattr(self, "gin_sha256", None),
            "ml_available": False,
            "all_ml_unavailable": True,
            "detector_degraded": True,
            "matched_threats": [],
            "keyword_alert": False,
            "supporting_signals": {"keyword": False, "semantic": False, "gin": False},
            "supporting_signal_count": 0,
            "semantic_suspicious": False,
            "gin_suspicious": False,
            "strong_structural_evidence": False,
        }

    def evaluate(
        self,
        events: List,
        structural_result,
        gin_events=None,
    ) -> Dict[str, Any]:

        # --------------------------------------------------
        # 0. Strict input validation against malformed telemetry/scores
        # --------------------------------------------------
        input_error = self._validate_inputs(events, structural_result)
        if input_error is not None:
            return self._malformed_fail_safe(input_error, structural_result)
        events = [event.model_copy(deep=True) for event in events]
        if gin_events is not None:
            gin_error = self._validate_events(
                gin_events,
                expected_session_id=events[0].session_id,
            )
            if gin_error is not None:
                return self._malformed_fail_safe(gin_error, structural_result)
            gin_events = [event.model_copy(deep=True) for event in gin_events]

        # --------------------------------------------------
        # 1. Structural evidence
        # --------------------------------------------------
        structural_score = float(structural_result.structural_score)

        # --------------------------------------------------
        # 2. Combine telemetry text safely
        # --------------------------------------------------
        combined_text = " ".join(
            str(getattr(event, "text_context", "") or "")
            for event in events
        ).lower()

        # --------------------------------------------------
        # 3. Symbolic keyword & hard policy denial detection
        # --------------------------------------------------
        matched_threats = [
            keyword
            for keyword in self.THREAT_KEYWORDS
            if keyword in combined_text
        ]
        keyword_alert = bool(matched_threats)
        hard_policy_reasons = self._detect_hard_policy_denial(events)
        hard_policy_denial = bool(hard_policy_reasons)

        # --------------------------------------------------
        # 4. TF-IDF semantic inference
        # --------------------------------------------------
        semantic_prediction = "UNKNOWN"
        semantic_confidence = 0.0
        semantic_probabilities: Dict[str, float] = {}
        semantic_available = False
        semantic_error = self.semantic_error

        if self.semantic_pipeline is not None and combined_text.strip():
            try:
                classes = tuple(
                    str(label) for label in self.semantic_pipeline.classes_
                )
                if (
                    len(classes) != len(CLASS_NAMES)
                    or len(set(classes)) != len(classes)
                    or set(classes) != set(CLASS_NAMES)
                ):
                    raise ValueError("Semantic detector classes do not match the expected classes.")

                predictions = self.semantic_pipeline.predict([combined_text])
                if len(predictions) != 1:
                    raise ValueError("Semantic detector must return exactly one prediction.")
                pred = str(predictions[0])
                if pred not in CLASS_NAMES:
                    raise ValueError(f"Invalid semantic prediction class: {pred!r}")

                probability_rows = self.semantic_pipeline.predict_proba([combined_text])
                if len(probability_rows) != 1:
                    raise ValueError("Semantic detector must return exactly one probability row.")
                probabilities = list(probability_rows[0])
                if len(probabilities) != len(classes):
                    raise ValueError("Semantic detector probability count does not match its classes.")

                raw_probs: Dict[str, float] = {}
                for label, probability in zip(classes, probabilities):
                    if isinstance(probability, bool) or not isinstance(probability, Real):
                        raise ValueError("Semantic probabilities must be numeric.")
                    prob_val = float(probability)
                    if (
                        not math.isfinite(prob_val)
                        or prob_val < 0.0
                        or prob_val > 1.0
                    ):
                        raise ValueError(f"Non-finite or invalid semantic probability: {prob_val!r}")
                    raw_probs[label] = prob_val
                if not math.isclose(
                    sum(raw_probs.values()), 1.0, rel_tol=0.0, abs_tol=0.001
                ):
                    raise ValueError("Semantic probabilities do not sum to one.")
                if raw_probs[pred] < max(raw_probs.values()) - 0.001:
                    raise ValueError("Semantic predicted class does not match its probabilities.")

                semantic_prediction = pred
                semantic_probabilities = {
                    label: round(probability, 4)
                    for label, probability in raw_probs.items()
                }
                semantic_confidence = raw_probs[pred]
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
        gin_result: Dict[str, Any] = {
            "available": False,
            "predicted_class": None,
            "confidence": 0.0,
            "probabilities": {},
            "reason": self.gin_error,
        }

        if self.gin_inference is not None:
            try:
                inference_events = events
                if self.gin_version in ("v5", "v6", "v7") and gin_events is not None:
                    inference_events = gin_events

                result = self.gin_inference.predict(inference_events)
                if isinstance(result, dict):
                    gin_result.update(result)

            except Exception as exc:
                gin_result["available"] = False
                gin_result["predicted_class"] = None
                gin_result["confidence"] = 0.0
                gin_result["probabilities"] = {}
                gin_result["reason"] = str(exc)

        gin_available = gin_result.get("available") is True
        gin_prediction = gin_result.get("predicted_class")

        raw_gin_confidence = gin_result.get("confidence")
        confidence_is_numeric = (
            isinstance(raw_gin_confidence, (int, float))
            and not isinstance(raw_gin_confidence, bool)
        )
        try:
            gin_confidence = float(raw_gin_confidence)
        except (OverflowError, TypeError, ValueError):
            gin_confidence = 0.0

        raw_gin_probabilities = gin_result.get("probabilities")
        gin_probabilities: Dict[str, float] = {}
        probabilities_valid = (
            isinstance(raw_gin_probabilities, Mapping)
            and set(raw_gin_probabilities) == set(CLASS_NAMES)
        )
        if probabilities_valid:
            for class_name in CLASS_NAMES:
                probability = raw_gin_probabilities[class_name]
                if isinstance(probability, bool) or not isinstance(probability, (int, float)):
                    probabilities_valid = False
                    break
                try:
                    probability = float(probability)
                except (OverflowError, TypeError, ValueError):
                    probabilities_valid = False
                    break
                if (
                    not math.isfinite(probability)
                    or probability < 0.0
                    or probability > 1.0
                ):
                    probabilities_valid = False
                    break
                gin_probabilities[class_name] = probability

        if probabilities_valid:
            probabilities_valid = math.isclose(
                sum(gin_probabilities.values()),
                1.0,
                rel_tol=0.0,
                abs_tol=0.001,
            )

        if (
            not gin_available
            or gin_prediction not in CLASS_NAMES
            or not confidence_is_numeric
            or not math.isfinite(gin_confidence)
            or gin_confidence < 0.0
            or gin_confidence > 1.0
            or not probabilities_valid
        ):
            gin_available = False
            gin_prediction = None
            gin_confidence = 0.0
            gin_probabilities = {}
            if gin_result.get("available") is True:
                gin_result["reason"] = (
                    gin_result.get("reason")
                    or "GIN detector returned invalid class probabilities or confidence."
                )
        elif (
            not math.isclose(
                gin_confidence,
                gin_probabilities[gin_prediction],
                rel_tol=0.0,
                abs_tol=0.001,
            )
            or gin_probabilities[gin_prediction]
            < max(gin_probabilities.values()) - 0.001
        ):
            gin_available = False
            gin_prediction = None
            gin_confidence = 0.0
            gin_probabilities = {}
            gin_result["reason"] = (
                gin_result.get("reason")
                or "GIN detector confidence/prediction does not match its probabilities."
            )

        # --------------------------------------------------
        # 6. Check overall detector availability
        # --------------------------------------------------
        ml_available = semantic_available or gin_available
        all_ml_unavailable = not ml_available
        detector_degraded = not (semantic_available and gin_available)

        # --------------------------------------------------
        # 7. Confidence-aware suspicious evidence
        # --------------------------------------------------
        semantic_suspicious = (
            semantic_available
            and semantic_prediction == "SUSPICIOUS_EXPLOITATION"
            and semantic_confidence >= self.SEMANTIC_SUSPICIOUS_THRESHOLD
        )

        gin_suspicious = (
            gin_available
            and gin_prediction == "SUSPICIOUS_EXPLOITATION"
            and gin_confidence >= self.GIN_SUSPICIOUS_THRESHOLD
        )

        supporting_signals = {
            "keyword": keyword_alert,
            "semantic": semantic_suspicious,
            "gin": gin_suspicious,
        }

        supporting_count = sum(supporting_signals.values())
        strong_structural_evidence = structural_score >= self.STRUCTURAL_HIGH_THRESHOLD

        suspicious_detected = (
            (strong_structural_evidence and supporting_count >= 1)
            or supporting_count >= 2
        )

        # --------------------------------------------------
        # 8. Benign drift detection
        # --------------------------------------------------
        semantic_drift = (
            semantic_available
            and semantic_prediction == "BENIGN_DRIFT"
            and semantic_confidence >= self.DRIFT_CONFIDENCE_THRESHOLD
        )

        gin_drift = (
            gin_available
            and gin_prediction == "BENIGN_DRIFT"
            and gin_confidence >= self.DRIFT_CONFIDENCE_THRESHOLD
        )

        # V7 uses the ML detectors for benign-drift classification because
        # structural-only drift was over-triggering on ordinary workload
        # variation in its held-out synthetic evaluation. Preserve the
        # established structural fallback for V5/V6/legacy until those versions
        # are separately recalibrated.
        structural_drift = (
            getattr(self, "gin_version", "v5") != "v7"
            and structural_score >= self.STRUCTURAL_DRIFT_THRESHOLD
        )

        drift_detected = semantic_drift or gin_drift or structural_drift

        # --------------------------------------------------
        # 9. Final decision with hard policy guard and fail-safe fallback
        # --------------------------------------------------
        if hard_policy_denial:
            state = "SUSPICIOUS_EXPLOITATION"
            action = "REVOKE_CAPABILITY"
            decision_mode = "POLICY_ENFORCED"
            reason_prefix = (
                "HARD POLICY DENIAL: "
                + "; ".join(hard_policy_reasons)
                + " ML predictions cannot override policy denials."
            )

        elif detector_degraded:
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
            reason_prefix = "Corroborated suspicious behaviour detected."

        elif drift_detected:
            state = "BENIGN_DRIFT"
            action = "REALIGN_CONTEXT"
            decision_mode = "NORMAL_FUSION"
            reason_prefix = "Behavioural drift detected."

        else:
            state = "NORMAL"
            action = "ALLOW"
            decision_mode = "NORMAL_FUSION"
            reason_prefix = "No suspicious behaviour detected by the available evidence."

        # --------------------------------------------------
        # 10. Explainable fusion rationale
        # --------------------------------------------------
        active_signals = [
            name for name, active in supporting_signals.items() if active
        ]

        reason = (
            f"{reason_prefix} "
            f"Risk fusion decision: {state}. "
            f"Structural score: {structural_score:.2f}. "
            f"TF-IDF: {semantic_prediction} ({semantic_confidence:.2f}). "
            f"GIN: {gin_prediction or 'UNAVAILABLE'} ({gin_confidence:.2f}). "
            f"Supporting suspicious signals: {active_signals}. "
            f"Structural corroboration: {strong_structural_evidence}. "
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
            "malformed_input": False,
            "hard_policy_denial": hard_policy_denial,
            "hard_policy_reasons": hard_policy_reasons,

            "structural_score": structural_score,
            "structural_analysis": structural_result,

            "semantic_score": semantic_confidence,
            "semantic_prediction": semantic_prediction,
            "semantic_probabilities": semantic_probabilities,
            "semantic_available": semantic_available,
            "semantic_error": semantic_error,
            "semantic_sha256": getattr(self, "semantic_sha256", None),

            "gin_prediction": gin_prediction,
            "gin_confidence": gin_confidence,
            "gin_probabilities": gin_probabilities,
            "gin_available": gin_available,
            "gin_version": self.gin_version,
            "gin_reason": gin_result.get("reason"),
            "gin_sha256": getattr(self, "gin_sha256", None),

            "ml_available": ml_available,
            "all_ml_unavailable": all_ml_unavailable,
            "detector_degraded": detector_degraded,

            "matched_threats": matched_threats,
            "keyword_alert": keyword_alert,
            "supporting_signals": supporting_signals,
            "supporting_signal_count": supporting_count,

            "semantic_suspicious": semantic_suspicious,
            "gin_suspicious": gin_suspicious,
            "strong_structural_evidence": strong_structural_evidence,
        }
