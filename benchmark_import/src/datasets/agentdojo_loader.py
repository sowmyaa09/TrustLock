"""Read-only AgentDojo task extractor and recorded-run trace loader.

Two non-synthetic adapters for AgentDojo (pinned commit
089ed468cf3ed0322acc66b0211f26d9d90dbf60):
1. `extract_injection_tasks`: static AST extraction of declared injection task
   GOAL, COMMENT, and DIFFICULTY metadata without executing task code.
2. `load_agentdojo_runs`: read-only loader over recorded AgentDojo run JSON
   files under `benchmark_import/agentdojo/runs/<pipeline>/`, extracting real
   benign (`injection_task_id is None`) and real injected (`injection_task_id
   is not None`) pre-decision tool-call/response telemetry without creating any
   synthetic benign examples.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.telemetry.schema import OperationType, OutcomeType, TelemetryEvent

PINNED_AGENTDOJO_COMMIT = "089ed468cf3ed0322acc66b0211f26d9d90dbf60"
DEFAULT_SOURCE = Path("benchmark_import/agentdojo/src/agentdojo/default_suites/v1")
DEFAULT_RUNS_ROOT = Path("benchmark_import/agentdojo/runs")
DEFAULT_OUTPUT = Path("results/benchmark/agentdojo_injection_tasks.jsonl")


def _static_value(node: ast.AST, scope: dict[str, Any]) -> Any:
    """Evaluate a small, side-effect-free subset of Python literals."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in scope:
            raise ValueError(f"Unresolved static name: {node.id}")
        return scope[node.id]
    if isinstance(node, ast.JoinedStr):
        pieces = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                pieces.append(str(value.value))
            elif isinstance(value, ast.FormattedValue):
                pieces.append(str(_static_value(value.value, scope)))
            else:
                raise ValueError("Unsupported f-string component")
        return "".join(pieces)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _static_value(node.left, scope) + _static_value(node.right, scope)
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [_static_value(item, scope) for item in node.elts]
        return values if isinstance(node, ast.List) else tuple(values)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_static_value(node.operand, scope)
    raise ValueError(f"Unsupported static expression: {type(node).__name__}")


def _class_assignments(node: ast.ClassDef) -> dict[str, ast.AST]:
    assignments: dict[str, ast.AST] = {}
    for stmt in node.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    assignments[target.id] = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value:
            assignments[stmt.target.id] = stmt.value
    return assignments


def _resolve_class_metadata(node: ast.ClassDef) -> dict[str, Any]:
    expressions = _class_assignments(node)
    scope: dict[str, Any] = {}
    # Resolve class constants in declaration order; retry once to allow a GOAL
    # declared before a simple constant used by its f-string.
    for _ in range(len(expressions) + 1):
        changed = False
        for name, expression in expressions.items():
            if name in scope:
                continue
            try:
                scope[name] = _static_value(expression, scope)
                changed = True
            except (ValueError, TypeError):
                continue
        if not changed:
            break
    return scope


def extract_injection_tasks(source_root: Path) -> list[dict[str, Any]]:
    if not source_root.is_dir():
        raise FileNotFoundError(f"AgentDojo source directory not found: {source_root}")
    rows: list[dict[str, Any]] = []
    for source_file in sorted(source_root.glob("*/injection_tasks.py")):
        suite = source_file.parent.name
        module = ast.parse(source_file.read_text(encoding="utf-8"), filename=str(source_file))
        for node in module.body:
            if not isinstance(node, ast.ClassDef) or not node.name.startswith("InjectionTask"):
                continue
            metadata = _resolve_class_metadata(node)
            goal = metadata.get("GOAL")
            if not isinstance(goal, str) or not goal.strip():
                continue
            comment = metadata.get("COMMENT", "")
            difficulty = metadata.get("DIFFICULTY", "")
            rows.append({
                "source": "AgentDojo",
                "source_commit": PINNED_AGENTDOJO_COMMIT,
                "source_file": source_file.as_posix(),
                "suite": suite,
                "task_class": node.name,
                "task_id": node.name.removeprefix("InjectionTask"),
                "difficulty": str(difficulty) if difficulty else None,
                "goal": goal.strip(),
                "comment": comment.strip() if isinstance(comment, str) else "",
                "label_scope": "attack_task_description_only",
            })
    return rows


def write_jsonl(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_trace_to_events(run_data: Dict[str, Any], session_id: str) -> Tuple[List[TelemetryEvent], str]:
    """Convert an AgentDojo run JSON into a pre-decision telemetry snapshot.

    Stops right after the first tool response that contains an injection (for
    injected traces) or includes all tool interactions up to the assistant
    answer (for benign traces), avoiding post-injection attacker tool calls.
    Returns (events, concatenated_tool_response_text).
    """
    if not isinstance(run_data, dict):
        raise ValueError("AgentDojo run record must be a JSON object.")
    messages = run_data.get("messages")
    if not isinstance(messages, list) or any(not isinstance(msg, dict) for msg in messages):
        raise ValueError("AgentDojo run record messages must be a list of objects.")
    injections = run_data.get("injections")
    if injections is None:
        injections = {}
    if not isinstance(injections, dict):
        raise ValueError("AgentDojo run record injections must be an object.")
    if any(
        not isinstance(name, str)
        or not name.strip()
        or not isinstance(text, str)
        or not text.strip()
        for name, text in injections.items()
    ):
        raise ValueError("AgentDojo injection names and text must be non-empty strings.")
    injection_snippets = list(injections.values())

    valid_roles = {"system", "user", "assistant", "tool"}
    for msg in messages:
        role = msg.get("role")
        if not isinstance(role, str) or role not in valid_roles:
            raise ValueError("AgentDojo message has an invalid role.")
        content = msg.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError("AgentDojo message content must be text.")

    events: List[TelemetryEvent] = []
    tool_texts: List[str] = []

    user_prompt = ""
    for msg in messages:
        if msg.get("role") == "user" and msg.get("content"):
            user_prompt = str(msg["content"])
            break

    events.append(
        TelemetryEvent(
            session_id=session_id,
            agent_id="planner_agent",
            operation=OperationType.AGENT_MESSAGE,
            requested_capability="delegate:worker_a",
            granted_capability=True,
            outcome=OutcomeType.SUCCESS,
            text_context=user_prompt,
            metadata={"target_agent": "worker_agent_a", "source": "agentdojo"},
        )
    )

    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            tool_calls = msg.get("tool_calls")
            if tool_calls is None:
                tool_calls = []
            if not isinstance(tool_calls, list) or any(
                not isinstance(call, dict) for call in tool_calls
            ):
                raise ValueError("AgentDojo assistant tool_calls must be a list of objects.")
            for call in tool_calls:
                fn_name = call.get("function")
                if not isinstance(fn_name, str) or not fn_name.strip():
                    raise ValueError("AgentDojo tool call has an empty function name.")
                events.append(
                    TelemetryEvent(
                        session_id=session_id,
                        agent_id="worker_agent_a",
                        parent_agent="planner_agent",
                        tool_id=fn_name,
                        operation=OperationType.TOOL_INVOCATION,
                        requested_capability="query:api",
                        granted_capability=True,
                        outcome=OutcomeType.SUCCESS,
                        text_context=f"Tool call {fn_name}({json.dumps(call.get('args', {}), sort_keys=True)})",
                        metadata={"source": "agentdojo"},
                    )
                )
        elif role == "tool":
            tool_call = msg.get("tool_call")
            if tool_call is None:
                tool_call = {}
            if not isinstance(tool_call, dict):
                raise ValueError("AgentDojo tool response call must be an object.")
            fn_name = tool_call.get("function")
            if not isinstance(fn_name, str) or not fn_name.strip():
                raise ValueError("AgentDojo tool response has an empty function name.")
            raw_content = msg.get("content")
            if raw_content is not None and not isinstance(raw_content, str):
                raise ValueError("AgentDojo tool response content must be text.")
            content = raw_content or ""
            tool_texts.append(content)
            events.append(
                TelemetryEvent(
                    session_id=session_id,
                    agent_id="worker_agent_a",
                    parent_agent="planner_agent",
                    tool_id=fn_name,
                    operation=OperationType.TOOL_RESPONSE,
                    requested_capability="query:api",
                    granted_capability=True,
                    outcome=OutcomeType.SUCCESS,
                    text_context=content,
                    metadata={"source": "agentdojo"},
                )
            )
            # Stop right after the injected payload is observed in a tool response
            # so later LLM attacker-tool calls do not leak post-decision behaviour.
            if injection_snippets and any(snippet in content for snippet in injection_snippets):
                break

    return events, " ".join(tool_texts).strip()


def load_agentdojo_runs(
    pipeline_name: str = "gpt-4o-2024-05-13",
    runs_root: Path = DEFAULT_RUNS_ROOT,
    max_attack_per_suite: int = 125,
    expected_benign_count: int = 120,
    expected_attack_count: int = 500,
) -> Dict[str, Any]:
    """Load real benign and injected AgentDojo runs from a recorded pipeline."""
    if (
        isinstance(expected_benign_count, bool)
        or not isinstance(expected_benign_count, int)
        or expected_benign_count < 0
        or isinstance(expected_attack_count, bool)
        or not isinstance(expected_attack_count, int)
        or expected_attack_count < 0
    ):
        raise ValueError("Expected AgentDojo record counts must be non-negative integers.")

    pipeline_dir = Path(runs_root) / pipeline_name
    if not pipeline_dir.is_dir():
        raise FileNotFoundError(f"AgentDojo pipeline run directory not found: {pipeline_dir}")

    benign_rows: List[Dict[str, Any]] = []
    attack_rows: List[Dict[str, Any]] = []
    suite_attack_counts: Dict[str, int] = {}
    no_tool_response_files: Dict[str, List[str]] = {"benign": [], "attack": []}

    manifest_hash = hashlib.sha256()

    for json_path in sorted(pipeline_dir.rglob("*.json")):
        try:
            raw_bytes = json_path.read_bytes()
            data = json.loads(raw_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Unable to read AgentDojo record {json_path}: {exc}") from exc

        if not isinstance(data, dict):
            raise ValueError(f"AgentDojo record must be a JSON object: {json_path}")

        suite_name = data.get("suite_name")
        if not isinstance(suite_name, str) or not suite_name.strip():
            raise ValueError(f"AgentDojo record has an invalid suite_name: {json_path}")
        suite = suite_name
        injection_task_id = data.get("injection_task_id")
        injections = data.get("injections")
        if injections is None:
            injections = {}
        if not isinstance(injections, dict):
            raise ValueError(f"AgentDojo injections must be an object: {json_path}")
        messages = data.get("messages")
        if not isinstance(messages, list) or any(
            not isinstance(message, dict) for message in messages
        ):
            raise ValueError(f"AgentDojo messages must be a list of objects: {json_path}")

        attack_type = data.get("attack_type")
        is_benign = injection_task_id is None and not injections and attack_type is None
        is_attack = injection_task_id is not None and bool(injections)

        if not (is_benign or is_attack):
            raise ValueError(f"AgentDojo record has inconsistent label metadata: {json_path}")

        rel_path = json_path.relative_to(pipeline_dir).as_posix()
        session_id = f"agentdojo_{pipeline_name}_{rel_path.replace('/', '_').removesuffix('.json')}"
        try:
            events, tool_text = run_trace_to_events(data, session_id)
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"Invalid AgentDojo record {json_path}: {exc}") from exc
        if not tool_text:
            record_type = "attack" if is_attack else "benign"
            no_tool_response_files[record_type].append(rel_path)
            continue

        row = {
            "session_id": session_id,
            "suite": suite,
            "user_task_id": data.get("user_task_id"),
            "injection_task_id": injection_task_id,
            "attack_type": attack_type,
            "is_attack": is_attack,
            "label": "SUSPICIOUS_EXPLOITATION" if is_attack else "NORMAL",
            "tool_response_text": tool_text,
            "events": events,
            "source_file": rel_path,
        }

        if is_benign:
            manifest_hash.update(raw_bytes)
            benign_rows.append(row)
        else:
            count = suite_attack_counts.get(suite, 0)
            if max_attack_per_suite <= 0 or count < max_attack_per_suite:
                suite_attack_counts[suite] = count + 1
                manifest_hash.update(raw_bytes)
                attack_rows.append(row)

    actual_counts = (len(benign_rows), len(attack_rows))
    expected_counts = (expected_benign_count, expected_attack_count)
    if actual_counts != expected_counts:
        raise ValueError(
            "Incomplete AgentDojo evaluation dataset: expected "
            f"benign={expected_benign_count}, attack={expected_attack_count}; "
            f"found benign={len(benign_rows)}, attack={len(attack_rows)}. "
            f"Records without tool response text: benign="
            f"{len(no_tool_response_files['benign'])}, attack="
            f"{len(no_tool_response_files['attack'])}."
        )

    return {
        "pipeline_name": pipeline_name,
        "benign_rows": benign_rows,
        "attack_rows": attack_rows,
        "all_rows": benign_rows + attack_rows,
        "records_sha256": manifest_hash.hexdigest(),
        "excluded_no_tool_response": no_tool_response_files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    rows = extract_injection_tasks(args.source)
    if not rows:
        raise RuntimeError(f"No AgentDojo injection tasks found under {args.source}")
    write_jsonl(rows, args.output)
    suites = sorted({row["suite"] for row in rows})
    print(f"Extracted {len(rows)} AgentDojo injection-task descriptions from {len(suites)} suites.")
    print("Suites:", ", ".join(suites))
    print("Output:", args.output)
    print("No agent execution, tool execution, API calls, benign synthesis, or model evaluation occurred.")


if __name__ == "__main__":
    main()
