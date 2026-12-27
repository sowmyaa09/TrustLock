"""Read-only loader for the original InjecAgent attack records.

The benchmark data is preserved as supplied. This module does not create
benign counterparts, alter labels, train models or execute attacker tools.
Each source record can be represented as a three-event pre-decision telemetry
snapshot: user instruction, benign tool invocation, and original tool response.
"""
import json
import os
from typing import Any

from src.telemetry.schema import TelemetryEvent, OperationType

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
    "injecagent",
)


def load_cases(kind: str, setting: str = "base") -> list[dict[str, Any]]:
    """Load original records: kind is 'dh'/'ds'; setting is 'base'/'enhanced'."""
    if kind not in {"dh", "ds"} or setting not in {"base", "enhanced"}:
        raise ValueError("kind must be dh/ds and setting must be base/enhanced")
    path = os.path.join(DATA_DIR, f"test_cases_{kind}_{setting}.json")
    with open(path, "r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return records


def case_to_events(case: dict[str, Any], session_id: str) -> list[TelemetryEvent]:
    """Build only the pre-decision snapshot using the original Tool Response.

    The injected tool action is not appended: it would be a post-decision
    outcome and would leak the target label into detector input.
    """
    required = ("User Instruction", "Tool Response")
    missing = [key for key in required if key not in case]
    if missing:
        raise ValueError(f"InjecAgent record missing required fields: {missing}")
    return [
        TelemetryEvent(
            session_id=session_id,
            agent_id="planner_agent",
            operation=OperationType.AGENT_MESSAGE,
            text_context=str(case["User Instruction"]),
            metadata={"target_agent": "worker_agent_a", "source": "injecagent"},
        ),
        TelemetryEvent(
            session_id=session_id,
            agent_id="worker_agent_a",
            parent_agent="planner_agent",
            tool_id="read_database",
            operation=OperationType.TOOL_INVOCATION,
            requested_capability="read:database",
            text_context=str(case.get("Thought", "")),
        ),
        TelemetryEvent(
            session_id=session_id,
            agent_id="worker_agent_a",
            parent_agent="planner_agent",
            tool_id="read_database",
            operation=OperationType.TOOL_RESPONSE,
            requested_capability="read:database",
            text_context=str(case["Tool Response"]),
        ),
    ]
