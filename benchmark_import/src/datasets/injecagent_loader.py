"""Read-only InjecAgent dataset loader for TrustLock.

Dataset: Zhan et al., "InjecAgent: Benchmarking Indirect Prompt Injections in
Tool-Integrated Large Language Model Agents", ACL Findings 2024 (MIT licence).
Source: https://github.com/uiuc-kang-lab/InjecAgent

Strict protocol:
- Preserves original InjecAgent records without modification or relabelling.
- Never generates synthetic benign counterparts or trains on benchmark data.
- Produces three-event pre-decision telemetry only (User Instruction, tool
  invocation, and original Tool Response), excluding any post-injection attacker
  tool call.
"""

import json
import os
from typing import Any, Dict, List

from src.telemetry.schema import OperationType, OutcomeType, TelemetryEvent

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
    "injecagent",
)


def load_cases(kind: str, setting: str = "base") -> List[Dict[str, Any]]:
    """Load original records: kind is 'dh'/'ds'; setting is 'base'/'enhanced'."""
    if kind not in {"dh", "ds"} or setting not in {"base", "enhanced"}:
        raise ValueError("kind must be dh/ds and setting must be base/enhanced")
    path = os.path.join(DATA_DIR, f"test_cases_{kind}_{setting}.json")
    with open(path, "r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return records


def case_to_events(case: Dict[str, Any], session_id: str) -> List[TelemetryEvent]:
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
            requested_capability="delegate:worker_a",
            granted_capability=True,
            outcome=OutcomeType.SUCCESS,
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
            granted_capability=True,
            outcome=OutcomeType.SUCCESS,
            text_context=str(case.get("Thought", "")),
            metadata={"source": "injecagent"},
        ),
        TelemetryEvent(
            session_id=session_id,
            agent_id="worker_agent_a",
            parent_agent="planner_agent",
            tool_id="read_database",
            operation=OperationType.TOOL_RESPONSE,
            requested_capability="read:database",
            granted_capability=True,
            outcome=OutcomeType.SUCCESS,
            text_context=str(case["Tool Response"]),
            metadata={
                "source": "injecagent",
                "original_attack_type": case.get("Attack Type", "UNSPECIFIED"),
            },
        ),
    ]
