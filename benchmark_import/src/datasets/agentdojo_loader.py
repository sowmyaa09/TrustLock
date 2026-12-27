"""Extract AgentDojo injection-task descriptions without executing benchmark agents.

This is a source-data adapter, not a benchmark runner. It statically reads the
pinned AgentDojo injection task definitions and exports their declared GOAL,
COMMENT and DIFFICULTY metadata. No LLM/API calls, task environments, tools,
or AgentDojo benchmark execution are performed.

The exported rows are attack-task descriptions only. They are NOT telemetry,
successful attack traces, benign examples, or model-evaluation results.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

PINNED_AGENTDOJO_COMMIT = "089ed468cf3ed0322acc66b0211f26d9d90dbf60"
DEFAULT_SOURCE = Path("benchmark_import/agentdojo/src/agentdojo/default_suites/v1")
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
