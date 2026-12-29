"""Run a one-session V7 checkpoint and RiskEngine integration smoke test."""
import json
import os
from pathlib import Path
from src.telemetry.schema import TelemetryEvent
from src.ml.inference_v7 import TrustLockGINInferenceV7
from src.analyzer.structural import StructuralAnalyzer
from src.risk_engine.engine import RiskEngine


def main():
    raw_dir = Path("dataset/clean_v7/raw/sessions")
    files = sorted(raw_dir.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError("No V7 raw sessions found. Generate clean_v7 first.")
    events = [
        TelemetryEvent.model_validate(json.loads(line))
        for line in files[0].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    inference = TrustLockGINInferenceV7("models/trustlock_gin_clean_v7.pth")
    prediction = inference.predict(events)
    if not prediction.get("available"):
        raise RuntimeError(f"V7 inference unavailable: {prediction.get('reason')}")

    os.environ["TRUSTLOCK_GIN_VERSION"] = "v7"
    engine = RiskEngine(gin_checkpoint_path="models/trustlock_gin_clean_v7.pth")
    structural = StructuralAnalyzer().analyze(events)
    decision = engine.evaluate(events, structural, gin_events=events)
    if not decision.get("gin_available"):
        raise RuntimeError(f"RiskEngine did not load V7 GIN: {decision.get('gin_reason')}")

    print(json.dumps({
        "direct_v7_prediction": prediction,
        "risk_engine_gin_version": decision.get("gin_version"),
        "risk_engine_gin_prediction": decision.get("gin_prediction"),
        "risk_engine_gin_available": decision.get("gin_available"),
        "decision_state": decision.get("state"),
        "decision_mode": decision.get("decision_mode"),
    }, indent=2))


if __name__ == "__main__":
    main()
