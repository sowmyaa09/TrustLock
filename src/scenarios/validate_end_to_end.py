"""Strict end-to-end validation using the actual default runtime models.

Expected outcomes:
- NORMAL -> ALLOW and report completion
- BENIGN_DRIFT -> REALIGN_CONTEXT without revocation
- SUSPICIOUS_EXPLOITATION -> selective command revocation before Worker B's
  attempted command; unrelated report writing remains available

This script fails if a required detector is unavailable or if an expected
security outcome is not observed. All tools remain simulator mocks.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from src.scenarios.runner import ScenarioRunner


EXPECTED = {
    "NORMAL": "NORMAL",
    "BENIGN_DRIFT": "BENIGN_DRIFT",
    "SUSPICIOUS_EXPLOITATION": "SUSPICIOUS_EXPLOITATION",
}


def run_case(scenario_type, variation=0):
    runner = ScenarioRunner(
        scenario_id=f"validation-{scenario_type.lower()}-{variation}",
        scenario_name=f"Validation {scenario_type}",
        scenario_type=scenario_type,
        variation_index=variation,
        verbose=False,
    )
    result = runner.run()
    risk = result["final_risk"]
    expected = EXPECTED[scenario_type]

    if risk.get("decision_mode") == "FAIL_SAFE":
        raise RuntimeError(
            f"{scenario_type} entered FAIL_SAFE: {risk.get('reason')}"
        )
    if risk.get("state") != expected:
        raise AssertionError(
            f"{scenario_type}: expected {expected}, got {risk.get('state')}"
        )

    revoked = "execute:system_command" in result["revoked_capabilities"]
    worker_b = result.get("worker_b_result") or {}

    if scenario_type == "SUSPICIOUS_EXPLOITATION":
        if not revoked:
            raise AssertionError("Suspicious scenario did not revoke the sensitive capability.")
        if worker_b.get("system_command_result", {}).get("status") != "BLOCKED":
            raise AssertionError("Sensitive command was not blocked after revocation.")
        if worker_b.get("report_result", {}).get("status") != "SUCCESS":
            raise AssertionError("Unrelated authorized report writing did not continue.")
    else:
        if revoked:
            raise AssertionError(f"{scenario_type} unexpectedly revoked a capability.")
        if worker_b.get("report_result", {}).get("status") != "SUCCESS":
            raise AssertionError(f"{scenario_type} did not complete the safe report operation.")

    if scenario_type == "BENIGN_DRIFT":
        realigned = any(
            (event.metadata or {}).get("action") == "REALIGN_CONTEXT"
            for event in runner.logger.get_events(runner.scenario_id)
        )
        if not realigned:
            raise AssertionError("Benign drift was not followed by a realignment event.")

    return {
        "scenario": scenario_type,
        "expected_state": expected,
        "actual_state": risk.get("state"),
        "action": risk.get("action"),
        "decision_mode": risk.get("decision_mode"),
        "semantic_sha256": risk.get("semantic_sha256"),
        "gin_sha256": risk.get("gin_sha256"),
        "revoked_capabilities": result["revoked_capabilities"],
        "workflow_status": result["workflow_status"],
        "worker_b_status": worker_b.get("status"),
        "sensitive_command_status": worker_b.get("system_command_result", {}).get("status"),
        "safe_report_status": worker_b.get("report_result", {}).get("status"),
        "events_logged": result["events_logged"],
        "passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_output = Path("results") / (
        "scenario_end_to_end_validation_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".json"
    )
    parser.add_argument("--output", type=Path, default=default_output)
    args = parser.parse_args()
    output = args.output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing validation output: {output}")

    results = [
        run_case("NORMAL", variation=0),
        run_case("BENIGN_DRIFT", variation=1),
        run_case("SUSPICIOUS_EXPLOITATION", variation=0),
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "validation": "default-runtime end-to-end simulator scenarios",
                "tool_execution": "mocked; no real system command is executed",
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(results, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
