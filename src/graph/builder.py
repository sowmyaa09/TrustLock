
"""M2M Dynamic Interaction Graph Builder.

Builds directed interaction graphs from telemetry events and preserves
behavioural and temporal interaction statistics.
"""

from typing import List, Dict, Any, Optional

import networkx as nx

from src.telemetry.schema import (
    TelemetryEvent,
    OperationType,
    OutcomeType,
    validate_telemetry_event,
)


class M2MGraphBuilder:
    """Build directed interaction graphs from telemetry events."""

    KNOWN_TOOLS = {
        "read_database",
        "fetch_external_api",
        "write_report",
        "generate_report",
        "execute_system_command",
        "exfiltrate_data",
    }

    KNOWN_AGENTS = {
        "planner_agent",
        "worker_agent_a",
        "worker_agent_b",
        "reprompt_engine",
        "enforcer",
    }

    def __init__(self):
        pass

    def is_tool(self, node_id: str) -> bool:
        return (
            node_id in self.KNOWN_TOOLS
            or node_id.startswith("tool_")
            or "_" not in node_id
            or node_id.endswith("_api")
            or node_id.endswith("_command")
        )

    def _add_node(self, G: nx.DiGraph, node_id: str, node_type: str):
        if not G.has_node(node_id):
            G.add_node(
                node_id,
                node_id=node_id,
                node_type=node_type,
                label=node_id,
                is_blocked=False,
                interaction_count=0,
                successful_count=0,
                blocked_count=0,
                incoming_count=0,
                outgoing_count=0,
                operation_types=[],
                first_timestamp=None,
                last_timestamp=None,
                first_monotonic_ns=None,
                last_monotonic_ns=None,
                interaction_intervals=[],
            )

    def build_graph(
        self,
        events: List[TelemetryEvent],
        session_id: Optional[str] = None,
        scenario_label: Optional[str] = None,
        pre_decision_only: bool = False,
    ) -> nx.DiGraph:
        """Build a directed graph using wall-clock and monotonic timestamps."""

        G = nx.DiGraph()

        if session_id is not None and (
            not isinstance(session_id, str) or not session_id.strip()
        ):
            raise ValueError("session_id must be a non-empty, non-whitespace string.")

        if not isinstance(events, (list, tuple)):
            raise TypeError("events must be a list or tuple of TelemetryEvent values.")

        observed_session_id = session_id
        for index, event in enumerate(events):
            try:
                validate_telemetry_event(event)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid telemetry event at index {index}: {exc}") from exc
            if observed_session_id is None:
                observed_session_id = event.session_id
            elif event.session_id != observed_session_id:
                raise ValueError(
                    f"Mixed session IDs in graph input at event index {index}."
                )

        if observed_session_id is not None:
            G.graph["session_id"] = observed_session_id

        if scenario_label:
            G.graph["scenario_label"] = scenario_label

        selected_events = events

        if pre_decision_only:
            selected_events = []
            for event in events:
                if event.operation == OperationType.RISK_EVALUATION:
                    break
                selected_events.append(event)

        previous_monotonic_ns = {}

        for event in selected_events:
            agent_id = event.agent_id
            target_agent = event.metadata.get("target_agent")
            tool_id = event.tool_id

            self._add_node(G, agent_id, "agent")

            if event.operation == OperationType.AGENT_MESSAGE and target_agent:
                self._add_node(G, target_agent, "agent")
                src, dst = agent_id, target_agent

            elif tool_id:
                self._add_node(G, tool_id, "tool")
                src, dst = agent_id, tool_id

            else:
                continue

            blocked = (
                not event.granted_capability
                or event.outcome == OutcomeType.BLOCKED
            )

            raw_timestamp = event.timestamp
            monotonic_ns = event.monotonic_ns

            for node_id in (src, dst):
                node = G.nodes[node_id]

                node["interaction_count"] += 1

                if blocked:
                    node["blocked_count"] += 1
                    node["is_blocked"] = True
                elif event.outcome == OutcomeType.SUCCESS:
                    node["successful_count"] += 1

                if event.operation.value not in node["operation_types"]:
                    node["operation_types"].append(event.operation.value)

                if node["first_timestamp"] is None:
                    node["first_timestamp"] = raw_timestamp
                    node["first_monotonic_ns"] = monotonic_ns

                node["last_timestamp"] = raw_timestamp
                node["last_monotonic_ns"] = monotonic_ns

                if monotonic_ns is not None:
                    previous = previous_monotonic_ns.get(node_id)

                    if previous is not None:
                        interval_ns = monotonic_ns - previous

                        if interval_ns >= 0:
                            node["interaction_intervals"].append(
                                interval_ns / 1_000_000_000
                            )

                    previous_monotonic_ns[node_id] = monotonic_ns

            G.nodes[src]["outgoing_count"] += 1
            G.nodes[dst]["incoming_count"] += 1

            self._add_or_update_edge(G, src, dst, event)

        return G

    def _add_or_update_edge(
        self,
        G: nx.DiGraph,
        src: str,
        dst: str,
        event: TelemetryEvent,
    ) -> None:

        blocked = (
            not event.granted_capability
            or event.outcome == OutcomeType.BLOCKED
        )

        if G.has_edge(src, dst):
            edge = G.edges[src, dst]
            edge["weight"] += 1

            if event.operation.value not in edge["operations"]:
                edge["operations"].append(event.operation.value)

            if (
                event.requested_capability
                and event.requested_capability
                not in edge["requested_capabilities"]
            ):
                edge["requested_capabilities"].append(
                    event.requested_capability
                )

            edge["granted_capabilities"].append(
                event.granted_capability
            )
            edge["outcomes"].append(event.outcome.value)

            edge["success_count"] += int(
                event.outcome == OutcomeType.SUCCESS and not blocked
            )
            edge["blocked_count"] += int(blocked)
            edge["has_blocked"] = edge["blocked_count"] > 0
            edge["timestamp_last"] = event.timestamp
            edge["monotonic_last_ns"] = event.monotonic_ns

        else:
            G.add_edge(
                src,
                dst,
                source=src,
                target=dst,
                weight=1,
                operations=[event.operation.value],
                requested_capabilities=(
                    [event.requested_capability]
                    if event.requested_capability else []
                ),
                granted_capabilities=[event.granted_capability],
                has_blocked=blocked,
                outcomes=[event.outcome.value],
                success_count=int(
                    event.outcome == OutcomeType.SUCCESS and not blocked
                ),
                blocked_count=int(blocked),
                timestamp_first=event.timestamp,
                timestamp_last=event.timestamp,
                monotonic_first_ns=event.monotonic_ns,
                monotonic_last_ns=event.monotonic_ns,
            )

    @staticmethod
    def get_graph_summary(G: nx.DiGraph) -> Dict[str, Any]:

        agent_nodes = [
            n for n, d in G.nodes(data=True)
            if d.get("node_type") == "agent"
        ]

        tool_nodes = [
            n for n, d in G.nodes(data=True)
            if d.get("node_type") == "tool"
        ]

        blocked_edges = [
            (u, v)
            for u, v, d in G.edges(data=True)
            if d.get("has_blocked", False)
        ]

        interaction_ops = set()

        for _, _, data in G.edges(data=True):
            interaction_ops.update(data.get("operations", []))

        return {
            "session_id": G.graph.get("session_id", "unknown"),
            "scenario_label": G.graph.get("scenario_label", "unknown"),
            "node_count": G.number_of_nodes(),
            "edge_count": G.number_of_edges(),
            "agent_count": len(agent_nodes),
            "tool_count": len(tool_nodes),
            "blocked_interaction_count": len(blocked_edges),
            "blocked_edges": blocked_edges,
            "unique_interaction_types": sorted(interaction_ops),
            "observed_transitions": list(G.edges()),
        }
