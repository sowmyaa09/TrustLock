"""Run a one-session V7 checkpoint smoke test against raw V7 telemetry."""
import json
from pathlib import Path
from src.telemetry.schema import TelemetryEvent
from src.ml.inference_v7 import TrustLockGINInferenceV7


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
    model = TrustLockGINInferenceV7("models/trustlock_gin_clean_v7.pth")
    result = model.predict(events)
    if not result.get("available"):
        raise RuntimeError(f"V7 inference unavailable: {result.get('reason')}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
