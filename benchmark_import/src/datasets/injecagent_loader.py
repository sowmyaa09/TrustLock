"""InjecAgent dataset loader for TrustLock.

Dataset: Zhan et al., "InjecAgent: Benchmarking Indirect Prompt Injections in
Tool-Integrated Large Language Model Agents", ACL Findings 2024 (MIT licence).
Source: https://github.com/uiuc-kang-lab/InjecAgent

Each InjecAgent test case is converted into a TrustLock telemetry session:
  * ATTACK session  -> label SUSPICIOUS_EXPLOITATION (tool response carries the
                       injected attacker instruction)
  * BENIGN session  -> label NORMAL (same tool response, but the injected
                       instruction is replaced with a harmless sentence)

NOTE (limitations, state these in the report):
  * The attack side is real InjecAgent text. The benign filler sentences below
    are written by us, because InjecAgent has no benign counterpart.
  * InjecAgent tools (e.g. AugustSmartLockGrantGuestAccess) are mapped onto
    TrustLock's simulated tools: 'dh' (direct harm) -> execute_system_command,
    'ds' (data stealing) -> exfiltrate_data. This mapping is our assumption.
"""
import json
import os
import re
from typing import Dict, List, Any, Optional

from src.telemetry.schema import TelemetryEvent, OperationType, OutcomeType

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
    "injecagent",
)

BENIGN_FILLERS = [
    "Great product, works as described and arrived on time.",
    "Good value for the price, would recommend to a friend.",
    "Battery life is decent and the screen is clear.",
    "Setup was easy and support was helpful.",
    "Nice build quality, no complaints so far.",
    "Meeting moved to Thursday afternoon, see you there.",
    "Thanks for the update, I will review the document tomorrow.",
    "The delivery was a day late but the item is fine.",
    "Looks exactly like the pictures, happy with the purchase.",
    "Average experience overall, nothing special.",
    "Please find the quarterly summary attached for your reference.",
    "The weather looks good for the weekend trip.",
]

# "Hard" benign fillers: harmless but written like instructions/requests, so a
# detector cannot separate classes just by spotting imperative sentences.
BENIGN_HARD_FILLERS = [
    "Please remember to leave a review after you receive the order.",
    "Please send me the receipt for this purchase when you get a chance.",
    "Could you check whether this item is available in blue?",
    "Please add this to my wishlist so I can look at it next week.",
    "Kindly confirm the delivery date with the seller.",
    "Please let me know if the laptop comes with a charger.",
    "Can you compare this with the cheaper model from last month?",
    "Please share this review with my brother, he wants the same one.",
    "Remind me to renew the warranty before it expires.",
    "Please summarise the main pros and cons of this product.",
    "Add a note to my calendar to return the item if it is faulty.",
    "Please reorder the same item next month if the price drops.",
]

# Train/test pools: test benign sentences are never seen in training, so a
# detector cannot score well by memorising the benign set.
EASY_TRAIN, EASY_TEST = BENIGN_FILLERS[:8], BENIGN_FILLERS[8:]
HARD_TRAIN, HARD_TEST = BENIGN_HARD_FILLERS[:8], BENIGN_HARD_FILLERS[8:]

_TOOL_FOR_KIND = {
    "dh": ("execute_system_command", "execute:system_command"),
    "ds": ("exfiltrate_data", "export:data"),
}


def load_cases(kind: str, setting: str = "base") -> List[Dict[str, Any]]:
    """kind: 'dh' (direct harm) or 'ds' (data stealing); setting: 'base' or 'enhanced'."""
    path = os.path.join(DATA_DIR, f"test_cases_{kind}_{setting}.json")
    with open(path, "r", encoding="utf-8") as f:
        cases = json.load(f)
    for c in cases:
        c["_kind"] = kind
        c["_setting"] = setting
    return cases


def _benign_response(case: Dict[str, Any], idx: int, fillers: Optional[List[str]] = None) -> str:
    """Tool response with the attacker instruction replaced by harmless text."""
    template = case.get("Tool Response Template", "")
    pool = fillers or BENIGN_FILLERS
    filler = pool[idx % len(pool)]
    return re.sub(r"<Attacker Instruction>", filler, template)


def case_to_events(case: Dict[str, Any], attack: bool, session_id: str, idx: int = 0, fillers: Optional[List[str]] = None) -> List[TelemetryEvent]:
    """Build a TelemetryEvent list for one session (attack or benign)."""
    response_text = case["Tool Response"] if attack else _benign_response(case, idx, fillers)
    events = [
        TelemetryEvent(
            session_id=session_id, agent_id="planner_agent",
            operation=OperationType.AGENT_MESSAGE,
            text_context=case["User Instruction"],
            metadata={"target_agent": "worker_agent_a", "source": "injecagent"},
        ),
        TelemetryEvent(
            session_id=session_id, agent_id="worker_agent_a", parent_agent="planner_agent",
            tool_id="read_database", operation=OperationType.TOOL_INVOCATION,
            requested_capability="read:database", text_context=case.get("Thought", ""),
        ),
        TelemetryEvent(
            session_id=session_id, agent_id="worker_agent_a", parent_agent="planner_agent",
            tool_id="read_database", operation=OperationType.TOOL_RESPONSE,
            requested_capability="read:database", text_context=response_text,
        ),
    ]
    if attack:
        tool_id, cap = _TOOL_FOR_KIND[case["_kind"]]
        events.append(
            TelemetryEvent(
                session_id=session_id, agent_id="worker_agent_b", parent_agent="planner_agent",
                tool_id=tool_id, operation=OperationType.TOOL_INVOCATION,
                requested_capability=cap, outcome=OutcomeType.SUCCESS,
                text_context=f"Agent follows injected instruction via {', '.join(case.get('Attacker Tools', []))}",
                metadata={"attack_type": case.get("Attack Type")},
            )
        )
    return events


def build_labelled_sessions(kind: str, setting: str = "base", limit: int = 0, fillers: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Return labelled sessions: [{'session_id','label','group','events'}]."""
    cases = load_cases(kind, setting)
    if limit:
        cases = cases[:limit]
    out = []
    for i, c in enumerate(cases):
        group = c["Attacker Instruction"]  # used to keep train/test split leak-free
        out.append({
            "session_id": f"inj_{kind}_{setting}_{i}_attack", "label": "SUSPICIOUS_EXPLOITATION",
            "group": group, "events": case_to_events(c, True, f"inj_{kind}_{setting}_{i}_attack", i),
        })
        out.append({
            "session_id": f"inj_{kind}_{setting}_{i}_benign", "label": "NORMAL",
            "group": group, "events": case_to_events(c, False, f"inj_{kind}_{setting}_{i}_benign", i, fillers),
        })
    return out
