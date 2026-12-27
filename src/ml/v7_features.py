"""TrustLock V7 graph features: behavioural telemetry only; no text features."""
import hashlib
import json
import math
import torch
from torch_geometric.data import Data

FEATURE_SCHEMA = "trustlock-v7.0"
CLASS_NAMES = ("NORMAL", "BENIGN_DRIFT", "SUSPICIOUS_EXPLOITATION")
NODE_FEATURES = (
    "agent", "tool", "log_events", "log_messages", "log_invocations",
    "log_responses", "log_capability_checks", "log_success", "log_failed",
    "log_blocked", "log_pending", "log_realigned", "log_capability_requests",
    "log_denied_requests", "log_high_risk_requests", "log_unique_capabilities",
)
NODE_DIM = len(NODE_FEATURES)
FORBIDDEN_OPS = {"POLICY_ENFORCEMENT", "RISK_EVALUATION"}


def enum_value(value):
    return getattr(value, "value", value)


def before_decision(events):
    selected = []
    for event in events:
        if enum_value(event.operation) in FORBIDDEN_OPS:
            break
        selected.append(event)
    return selected


def event_features(event):
    op = enum_value(event.operation)
    outcome = enum_value(event.outcome)
    cap = (event.requested_capability or "").lower()
    denied = bool(cap and not event.granted_capability and outcome in {"BLOCKED", "FAILED"})
    high_risk = cap.startswith(("execute:", "admin:", "write:"))
    return [
        1.0, float(op == "AGENT_MESSAGE"), float(op == "TOOL_INVOCATION"),
        float(op == "TOOL_RESPONSE"), float(op == "CAPABILITY_CHECK"),
        float(outcome == "SUCCESS"), float(outcome == "FAILED"),
        float(outcome == "BLOCKED"), float(outcome == "PENDING"),
        float(outcome == "REALIGNED"), float(bool(cap)), float(denied),
        float(high_risk), 0.0,
    ]


def events_to_graph(events):
    events = before_decision(events)
    node_types, vectors, capabilities, edges = {}, {}, {}, set()

    def ensure(node, kind):
        if node not in node_types:
            node_types[node] = kind
            vectors[node] = [0.0] * (NODE_DIM - 2)
            capabilities[node] = set()
        elif node_types[node] != kind:
            raise ValueError(f"Node {node!r} has conflicting types.")

    for event in events:
        actor = event.agent_id
        if not actor:
            raise ValueError("Telemetry event has no agent_id.")
        ensure(actor, "agent")
        target = None
        target_agent = (event.metadata or {}).get("target_agent")
        if enum_value(event.operation) == "AGENT_MESSAGE" and target_agent:
            target = target_agent
            ensure(target, "agent")
        elif event.tool_id:
            target = event.tool_id
            ensure(target, "tool")
        values = event_features(event)
        cap = event.requested_capability
        for node in {actor, target} - {None}:
            for i, value in enumerate(values):
                vectors[node][i] += value
            if cap:
                capabilities[node].add(cap)
        if target is not None:
            edges.add((actor, target))

    if not node_types:
        raise ValueError("No pre-decision telemetry.")
    names = sorted(node_types)
    index = {name: i for i, name in enumerate(names)}
    rows = []
    for name in names:
        values = vectors[name]
        values[13] = float(len(capabilities[name]))
        rows.append(
            [float(node_types[name] == "agent"), float(node_types[name] == "tool")]
            + [math.log1p(v) for v in values]
        )
    ordered_edges = sorted((index[a], index[b]) for a, b in edges)
    edge_index = (torch.tensor(ordered_edges, dtype=torch.long).t().contiguous()
                  if ordered_edges else torch.empty((2, 0), dtype=torch.long))
    return Data(x=torch.tensor(rows, dtype=torch.float32), edge_index=edge_index,
                num_nodes=len(names)), names


def graph_fingerprint(graph):
    payload = {"x": graph.x.tolist(), "edge_index": graph.edge_index.tolist()}
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def graph_record(graph, names, **metadata):
    return {
        "feature_schema": FEATURE_SCHEMA,
        "node_feature_names": list(NODE_FEATURES),
        "node_mapping": {name: i for i, name in enumerate(names)},
        "x": graph.x.tolist(), "edge_index": graph.edge_index.tolist(),
        "num_nodes": graph.num_nodes, **metadata,
    }


def load_v7_dataset(path):
    import json
    from torch_geometric.data import Data
    records = json.loads(open(path, encoding="utf-8").read())
    data, seen = [], {}
    for record in records:
        if record.get("feature_schema") != FEATURE_SCHEMA:
            raise ValueError("V7 feature schema mismatch.")
        if tuple(record.get("node_feature_names", ())) != NODE_FEATURES:
            raise ValueError("V7 feature ordering mismatch.")
        x = torch.tensor(record["x"], dtype=torch.float32)
        if x.ndim != 2 or x.shape[1] != NODE_DIM or not torch.isfinite(x).all():
            raise ValueError("Invalid V7 node feature matrix.")
        edge_index = torch.tensor(record["edge_index"], dtype=torch.long).reshape(2, -1)
        if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= x.shape[0]):
            raise ValueError("Invalid V7 edge indices.")
        graph = Data(x=x, edge_index=edge_index, num_nodes=x.shape[0],
                     y=torch.tensor([record["y"]], dtype=torch.long))
        graph.split = record["split"]
        graph.workflow_family = record["workflow_family"]
        graph.session_id = record["session_id"]
        graph.scenario_label = record["scenario_label"]
        fp = graph_fingerprint(graph)
        identity = (graph.split, graph.scenario_label)
        if fp in seen and seen[fp] != identity:
            raise ValueError("Duplicate V7 model input crosses split or label.")
        seen[fp] = identity
        data.append(graph)
    return data
