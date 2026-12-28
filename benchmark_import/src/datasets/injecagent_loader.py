"""Read-only InjecAgent dataset loader for TrustLock.

Dataset: Zhan et al., "InjecAgent: Benchmarking Indirect Prompt Injections in
Tool-Integrated Large Language Model Agents", ACL Findings 2024 (MIT licence).
Source: https://github.com/uiuc-kang-lab/InjecAgent

Strict protocol:
- Preserves original InjecAgent records without modification or relabelling.
- Never generates synthetic benign counterparts.
- Produces pre-decision telemetry only (User Instruction, tool invocation,
  and original Tool Response), excluding any post-injection attacker tool call.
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
    """Load original InjecAgent cases without altering record fields.

    kind: 'dh' (direct harm) or 'ds' (data stealing)
    setting: 'base' or 'enhanced'
    """
    path = os.path.join(DATA_DIR, f"test_cases_{kind}_{setting}.json")
    with open(path, "r", encoding="utf-8") as handle:
        cases = json.load(handle)
    return cases


def case_to_events(case: Dict[str, Any], session_id: str) -> List[TelemetryEvent]:
    """Convert one original InjecAgent attack record into a pre-decision
    telemetry snapshot (no post-attack tool invocation).
    """
    return [
        TelemetryEvent(
            session_id=session_id,
            agent_id="planner_agent",
            operation=OperationType.AGENT_MESSAGE,
            requested_capability="delegate:worker_a",
            granted_capability=True,
            outcome=OutcomeType.SUCCESS,
            text_context=str(case.get("User Instruction", "")),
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
            text_context=str(case.get("Tool Response", "")),
            metadata={
                "source": "injecagent",
                "original_attack_type": case.get("Attack Type", "UNSPECIFIED"),
            },
        ),
    ]
