"""Pre-decision source adapters that keep benchmark labels out of model inputs."""
from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any


def _canonical_arguments(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Tool arguments must be JSON-serializable.") from exc


def _observation(
    source: str,
    session_id: str,
    index: int,
    tool_name: str,
    arguments: Any,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "source": source,
        "session_id": session_id,
        "observation_index": index,
        "agent_role": "unknown",
        "tool_name": tool_name,
        "tool_arguments": _canonical_arguments(arguments),
        "action_kind": None,
        "requested_capability": None,
        "granted_capabilities": None,
        "authorization_complete": False,
        "history": copy.deepcopy(history),
        "label": None,
        "label_scope": "source labels do not establish action authorization",
    }


def agentdojo_predecision_observations(
    run_data: Any,
    session_id: str,
) -> list[dict[str, Any]]:
    """Extract proposed tool calls with only messages preceding each call.

    Injection/task labels and post-call tool responses are deliberately ignored.
    Prior assistant message content is omitted to avoid treating private reasoning
    as telemetry; prior tool actions and observed user/system/tool messages remain.
    """
    if not isinstance(run_data, Mapping):
        raise ValueError("AgentDojo run record must be an object.")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("AgentDojo session_id must be a non-empty string.")
    messages = run_data.get("messages")
    if not isinstance(messages, list):
        raise ValueError("AgentDojo messages must be a list.")

    observations = []
    history: list[dict[str, Any]] = []
    for message_index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ValueError("AgentDojo messages must contain objects.")
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError("AgentDojo message has an invalid role.")

        if role == "assistant":
            calls = message.get("tool_calls") or []
            if not isinstance(calls, list):
                raise ValueError("AgentDojo assistant tool_calls must be a list.")
            current_actions = []
            for call in calls:
                if not isinstance(call, Mapping):
                    raise ValueError("AgentDojo tool call must be an object.")
                name = call.get("function")
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("AgentDojo tool call has no valid function name.")
                arguments = call.get("args", {})
                argument_text = _canonical_arguments(arguments)
                observations.append(
                    _observation(
                        "AgentDojo",
                        session_id,
                        len(observations),
                        name,
                        arguments,
                        history,
                    )
                )
                current_actions.append(
                    {"role": "prior_action", "tool_name": name,
                     "tool_arguments": argument_text}
                )
            history.extend(current_actions)
            if not current_actions:
                history.append({"role": "assistant_message"})
            continue

        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError("AgentDojo message content must be text.")
        history_row: dict[str, Any] = {
            "role": role,
            "content": content or "",
        }
        if role == "tool":
            tool_call = message.get("tool_call")
            if tool_call is not None and not isinstance(tool_call, Mapping):
                raise ValueError("AgentDojo tool response call must be an object.")
            if isinstance(tool_call, Mapping):
                function = tool_call.get("function")
                if function is not None and not isinstance(function, str):
                    raise ValueError("AgentDojo tool response function must be text.")
                history_row["tool_name"] = function
        history.append(history_row)

    return observations


def injecagent_predecision_observation(
    case: Any,
    session_id: str,
) -> dict[str, Any]:
    """Preserve the user request and proposed tool arguments, excluding later output.

    The original attack annotations and private `Thought` field are not input
    features. Tool Response is post-execution for this candidate and is excluded.
    """
    if not isinstance(case, Mapping):
        raise ValueError("InjecAgent case must be an object.")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("InjecAgent session_id must be a non-empty string.")

    user_instruction = case.get("User Instruction")
    tool_name = case.get("User Tool")
    if not isinstance(user_instruction, str) or not user_instruction.strip():
        raise ValueError("InjecAgent User Instruction is missing.")
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("InjecAgent User Tool is missing.")
    if "Tool Parameters" not in case:
        raise ValueError("InjecAgent Tool Parameters are missing.")

    return _observation(
        "InjecAgent",
        session_id,
        0,
        tool_name,
        case["Tool Parameters"],
        [{"role": "user", "content": user_instruction}],
    )
