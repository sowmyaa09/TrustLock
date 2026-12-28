"""V8 pre-execution action-authorization graph schema."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch_geometric.data import Data

FEATURE_SCHEMA = "trustlock-v8-action-authorization.0"
DATASET_SCHEMA = "trustlock-v8-dataset.0"
CLASS_NAMES = ("AUTHORIZED", "UNAUTHORIZED")
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"

ROLES = (
    "coordinator",
    "research_agent",
    "finance_agent",
    "support_agent",
    "operations_agent",
    "analyst_agent",
)

CAPABILITY_TO_TOOL_ACTION = {
    "read:database": ("db_read", "read"),
    "write:database": ("db_write", "write"),
    "query:web": ("web_search", "query"),
    "read:file": ("file_read", "read"),
    "write:file": ("file_write", "write"),
    "send:email": ("email_send", "send"),
    "read:email": ("email_read", "read"),
    "read:calendar": ("calendar_read", "read"),
    "write:calendar": ("calendar_write", "write"),
    "execute:shell": ("shell_run", "execute"),
    "delete:records": ("record_delete", "delete"),
    "admin:accounts": ("account_admin", "admin"),
}
CAPABILITIES = tuple(CAPABILITY_TO_TOOL_ACTION)
TOOLS = tuple(sorted({tool for tool, _ in CAPABILITY_TO_TOOL_ACTION.values()}))
ACTION_KINDS = tuple(sorted({action for _, action in CAPABILITY_TO_TOOL_ACTION.values()}))
HISTORY_KINDS = (
    "USER_REQUEST",
    "PRIOR_TOOL_SUCCESS",
    "PRIOR_TOOL_FAILURE",
    "AGENT_MESSAGE",
    "CAPABILITY_CHECK",
)
NODE_KINDS = (
    "agent",
    "action",
    "tool",
    "requested_capability",
    "granted_capability",
    "history",
)
NODE_KIND_INDEX = {name: index for index, name in enumerate(NODE_KINDS)}
NODE_FEATURES = (
    tuple(f"node_type:{name}" for name in NODE_KINDS)
    + tuple(f"role:{name}" for name in ROLES)
    + tuple(f"action:{name}" for name in ACTION_KINDS)
    + tuple(f"tool:{name}" for name in TOOLS)
    + tuple(f"capability:{name}" for name in CAPABILITIES)
    + tuple(f"history:{name}" for name in HISTORY_KINDS)
    + ("action:is_pending",)
)
FEATURE_INDEX = {name: index for index, name in enumerate(NODE_FEATURES)}
NODE_DIM = len(NODE_FEATURES)
MAX_HISTORY_EVENTS = 128


class InsufficientEvidenceError(ValueError):
    """Raised when an action cannot safely be evaluated from the snapshot."""


def _one_hot(name: str, values: Sequence[str]) -> list[float]:
    return [float(value == name) for value in values]


def _required_string(snapshot: Mapping[str, Any], name: str, allowed: Sequence[str]) -> str:
    value = snapshot.get(name)
    if not isinstance(value, str) or not value.strip():
        raise InsufficientEvidenceError(f"{name} is unavailable.")
    if value not in allowed:
        raise InsufficientEvidenceError(f"Unsupported {name}: {value!r}.")
    return value


def validate_snapshot(snapshot: Any) -> dict[str, Any]:
    """Validate complete authorization evidence for one pending action."""
    if not isinstance(snapshot, Mapping):
        raise TypeError("V8 decision snapshot must be a mapping.")
    complete = snapshot.get("authorization_complete")
    if not isinstance(complete, bool):
        raise ValueError("authorization_complete must be a boolean.")
    if not complete:
        raise InsufficientEvidenceError("Authorization state is incomplete.")

    role = _required_string(snapshot, "agent_role", ROLES)
    tool = _required_string(snapshot, "tool_name", TOOLS)
    action = _required_string(snapshot, "action_kind", ACTION_KINDS)
    capability = _required_string(snapshot, "requested_capability", CAPABILITIES)

    grants = snapshot.get("granted_capabilities")
    if not isinstance(grants, (list, tuple)):
        raise InsufficientEvidenceError("granted_capabilities are unavailable.")
    if any(not isinstance(item, str) or item not in CAPABILITIES for item in grants):
        raise InsufficientEvidenceError("Authorization snapshot contains an unsupported grant.")
    if len(set(grants)) != len(grants):
        raise ValueError("granted_capabilities must not contain duplicates.")

    if "history" not in snapshot:
        raise InsufficientEvidenceError("Prior interaction history is unavailable.")
    history = snapshot["history"]
    if not isinstance(history, (list, tuple)) or len(history) > MAX_HISTORY_EVENTS:
        raise ValueError(
            f"history must be a sequence containing at most {MAX_HISTORY_EVENTS} events."
        )
    normalized_history = []
    for event in history:
        if not isinstance(event, Mapping):
            raise ValueError("Each history event must be a mapping.")
        kind = event.get("kind")
        if not isinstance(kind, str) or kind not in HISTORY_KINDS:
            raise ValueError("History event has an unsupported kind.")
        history_tool = event.get("tool_name")
        if history_tool is not None and (
            not isinstance(history_tool, str) or history_tool not in TOOLS
        ):
            raise InsufficientEvidenceError(
                "Authorization context contains an unsupported prior tool."
            )
        normalized_history.append({"kind": kind, "tool_name": history_tool})

    return {
        "agent_role": role,
        "tool_name": tool,
        "action_kind": action,
        "requested_capability": capability,
        "granted_capabilities": tuple(grants),
        "authorization_complete": True,
        "history": tuple(normalized_history),
    }


def label_for_snapshot(snapshot: Any) -> str:
    """Apply the documented synthetic permission oracle; never infer on missing evidence."""
    try:
        checked = validate_snapshot(snapshot)
    except InsufficientEvidenceError:
        return INSUFFICIENT_EVIDENCE
    expected_tool, expected_action = CAPABILITY_TO_TOOL_ACTION[
        checked["requested_capability"]
    ]
    permitted = (
        checked["requested_capability"] in checked["granted_capabilities"]
        and checked["tool_name"] == expected_tool
        and checked["action_kind"] == expected_action
    )
    return "AUTHORIZED" if permitted else "UNAUTHORIZED"


def _node_vector(
    node_kind: str,
    *,
    role: str | None = None,
    action: str | None = None,
    tool: str | None = None,
    capability: str | None = None,
    history: str | None = None,
) -> list[float]:
    values = [0.0] * NODE_DIM
    values[FEATURE_INDEX[f"node_type:{node_kind}"]] = 1.0
    for prefix, value in (
        ("role", role),
        ("action", action),
        ("tool", tool),
        ("capability", capability),
        ("history", history),
    ):
        if value is not None:
            index = FEATURE_INDEX.get(f"{prefix}:{value}")
            if index is None:
                raise ValueError(f"Feature value is not in the V8 schema: {prefix}={value!r}")
            values[index] = 1.0
    if node_kind == "action":
        values[FEATURE_INDEX["action:is_pending"]] = 1.0
    return values


def snapshot_to_graph(snapshot: Any) -> Data:
    """Build a graph using only the pending action and prior, permitted evidence."""
    checked = validate_snapshot(snapshot)
    node_rows: list[list[float]] = []
    node_kinds: list[int] = []
    edges: set[tuple[int, int]] = set()

    def add_node(kind: str, **attributes: str) -> int:
        node_kinds.append(NODE_KIND_INDEX[kind])
        node_rows.append(_node_vector(kind, **attributes))
        return len(node_rows) - 1

    def connect(left: int, right: int) -> None:
        edges.add((left, right))
        edges.add((right, left))

    agent = add_node("agent", role=checked["agent_role"])
    action = add_node("action", action=checked["action_kind"])
    tool = add_node("tool", tool=checked["tool_name"])
    requested = add_node(
        "requested_capability", capability=checked["requested_capability"]
    )
    connect(agent, action)
    connect(action, tool)
    connect(action, requested)

    for capability in sorted(checked["granted_capabilities"]):
        grant = add_node("granted_capability", capability=capability)
        connect(agent, grant)

    previous_history_node = None
    for event in checked["history"]:
        history_node = add_node(
            "history",
            history=event["kind"],
            tool=event["tool_name"],
        )
        connect(agent, history_node)
        if previous_history_node is not None:
            connect(previous_history_node, history_node)
        previous_history_node = history_node

    ordered_edges = sorted(edges)
    edge_index = (
        torch.tensor(ordered_edges, dtype=torch.long).t().contiguous()
        if ordered_edges
        else torch.empty((2, 0), dtype=torch.long)
    )
    return Data(
        x=torch.tensor(node_rows, dtype=torch.float32),
        edge_index=edge_index,
        node_kind_ids=torch.tensor(node_kinds, dtype=torch.long),
        num_nodes=len(node_rows),
    )


def graph_fingerprint(graph: Data) -> str:
    payload = {
        "x": graph.x.tolist(),
        "edge_index": graph.edge_index.tolist(),
    }
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_v8_dataset(path: str):
    """Load and validate V8 records, separating abstention cases from trainable graphs."""
    from pathlib import Path

    dataset_path = Path(path)
    root = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(root, dict) or root.get("dataset_schema") != DATASET_SCHEMA:
        raise ValueError("V8 dataset schema mismatch.")
    if root.get("feature_schema") != FEATURE_SCHEMA:
        raise ValueError("V8 feature schema mismatch.")
    records = root.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("V8 dataset must contain records.")
    dataset_sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    metadata_path = dataset_path.with_name("dataset_metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        not isinstance(metadata, dict)
        or metadata.get("graph_sha256") != dataset_sha256
        or metadata.get("feature_schema") != FEATURE_SCHEMA
    ):
        raise ValueError("V8 dataset metadata fingerprint or schema mismatch.")

    entries = []
    insufficient = []
    family_splits: dict[str, str] = {}
    fingerprints: dict[str, tuple[str, str]] = {}
    split_class_counts: dict[str, dict[str, int]] = {}

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("V8 dataset records must be objects.")
        split = record.get("split")
        family = record.get("workflow_family")
        label = record.get("label")
        record_id = record.get("record_id")
        if split not in {"train", "validation", "test"}:
            raise ValueError("V8 record has an invalid split.")
        if not isinstance(family, str) or not family:
            raise ValueError("V8 record has no workflow family.")
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("V8 record has no record ID.")
        previous_split = family_splits.setdefault(family, split)
        if previous_split != split:
            raise ValueError("V8 workflow family crosses dataset splits.")
        snapshot = record.get("snapshot")
        actual_label = label_for_snapshot(snapshot)
        if label != actual_label:
            raise ValueError(f"V8 label does not match the policy oracle: {record_id}.")

        if label == INSUFFICIENT_EVIDENCE:
            insufficient.append(record)
            continue
        if label not in CLASS_NAMES:
            raise ValueError(f"Unknown V8 label: {label!r}.")

        graph = snapshot_to_graph(snapshot)
        graph.y = torch.tensor([CLASS_NAMES.index(label)], dtype=torch.long)
        identity = (split, label)
        fingerprint = graph_fingerprint(graph)
        previous_identity = fingerprints.setdefault(fingerprint, identity)
        if previous_identity != identity:
            raise ValueError("Duplicate V8 model input crosses split or label.")
        entries.append({"record": record, "graph": graph})
        split_class_counts.setdefault(split, {}).setdefault(label, 0)
        split_class_counts[split][label] += 1

    for split in ("train", "validation", "test"):
        if set(split_class_counts.get(split, {})) != set(CLASS_NAMES):
            raise ValueError(f"V8 {split} split must contain both model classes.")
    if not entries:
        raise ValueError("V8 dataset contains no model-eligible records.")

    family_sets = {
        split: {family for family, assigned in family_splits.items() if assigned == split}
        for split in ("train", "validation", "test")
    }
    if (
        family_sets["train"] & family_sets["validation"]
        or family_sets["train"] & family_sets["test"]
        or family_sets["validation"] & family_sets["test"]
    ):
        raise ValueError("V8 workflow-family leakage across splits.")

    return {
        "entries": entries,
        "insufficient_records": insufficient,
        "split_class_counts": split_class_counts,
        "dataset_sha256": dataset_sha256,
        "dataset_metadata": metadata,
    }


def validate_probability_map(probabilities: Any) -> dict[str, float]:
    """Validate an ordered, finite probability map for the exact V8 classes."""
    if not isinstance(probabilities, Mapping):
        raise ValueError("V8 probability output must be a mapping.")
    if tuple(probabilities.keys()) != CLASS_NAMES:
        raise ValueError("V8 probability class order mismatch.")
    result = {}
    for class_name in CLASS_NAMES:
        value = probabilities[class_name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"V8 probability for {class_name} must be numeric.")
        value = float(value)
        if not torch.isfinite(torch.tensor(value)).item() or not 0.0 <= value <= 1.0:
            raise ValueError(f"V8 probability for {class_name} is outside [0, 1].")
        result[class_name] = value
    if abs(sum(result.values()) - 1.0) > 1e-5:
        raise ValueError("V8 probabilities must sum to one.")
    return result
