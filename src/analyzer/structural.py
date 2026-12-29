
"""Lightweight Structural Graph & Workflow Transition Analyzer.

Constructs dynamic interaction graphs from TelemetryEvents and evaluates
structural deviations, including unexpected transitions and excessive
repetition of tool invocations.
"""

from typing import List, Dict, Any, Tuple, Set, Optional

from pydantic import BaseModel, Field

from src.telemetry.schema import (
    TelemetryEvent,
    OperationType,
    validate_telemetry_event,
)


class StructuralAnalysisResult(BaseModel):
    """Output container for structural graph analysis evidence."""

    structural_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized structural anomaly score [0.0 - 1.0]"
    )

    observed_edges: List[Tuple[str, str]] = Field(
        default_factory=list,
        description="Directed edges in the session graph"
    )

    observed_nodes: List[str] = Field(
        default_factory=list,
        description="Unique active nodes in the interaction graph"
    )

    deviations: List[str] = Field(
        default_factory=list,
        description="Detected structural anomalies and deviations"
    )

    graph_metrics: Dict[str, Any] = Field(
        default_factory=dict,
        description="Graph metrics and transition frequencies"
    )


class StructuralAnalyzer:
    """Structural graph analyzer with frequency-based anomaly detection."""

    DEFAULT_BASELINE_EDGES: Set[Tuple[str, str]] = {
        ("planner_agent", "worker_agent_a"),
        ("worker_agent_a", "read_database"),
        ("worker_agent_a", "fetch_external_api"),
        ("planner_agent", "worker_agent_b"),
        ("worker_agent_b", "write_report"),
    }

    HIGH_RISK_TRANSITIONS: Set[Tuple[str, str]] = {
        ("worker_agent_a", "execute_system_command"),
        ("worker_agent_b", "execute_system_command"),
        ("worker_agent_a", "exfiltrate_data"),
        ("worker_agent_b", "exfiltrate_data"),
    }

    # Maximum expected occurrences of an edge in one workflow.
    # Repeated API calls are treated as drift evidence, not automatically
    # as malicious activity.
    FREQUENCY_THRESHOLDS: Dict[str, int] = {
        "fetch_external_api": 1,
        "read_database": 2,
        "write_report": 1,
    }

    def __init__(
        self,
        baseline_edges: Optional[Set[Tuple[str, str]]] = None,
        frequency_thresholds: Optional[Dict[str, int]] = None
    ):
        self.baseline_edges = (
            baseline_edges
            if baseline_edges is not None
            else self.DEFAULT_BASELINE_EDGES
        )

        self.frequency_thresholds = (
            frequency_thresholds
            if frequency_thresholds is not None
            else self.FREQUENCY_THRESHOLDS
        )

    def extract_graph(
        self,
        events: List[TelemetryEvent]
    ) -> Tuple[
        List[str],
        List[Tuple[str, str]],
        Dict[Tuple[str, str], int]
    ]:
        """Extract graph nodes, directed edges and edge frequencies."""

        nodes: Set[str] = set()
        edges: List[Tuple[str, str]] = []
        edge_counts: Dict[Tuple[str, str], int] = {}
        session_id = None

        if not isinstance(events, (list, tuple)):
            raise TypeError("events must be a list or tuple of TelemetryEvent values.")

        for index, event in enumerate(events):
            try:
                validate_telemetry_event(event)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid telemetry event at index {index}: {exc}"
                ) from exc
            if session_id is None:
                session_id = event.session_id
            elif event.session_id != session_id:
                raise ValueError(
                    f"Mixed session IDs in structural input at event index {index}."
                )

            nodes.add(event.agent_id)

            if event.operation == OperationType.AGENT_MESSAGE:

                target_agent = event.metadata.get("target_agent")

                if target_agent:
                    nodes.add(target_agent)

                    edge = (event.agent_id, target_agent)

                    edges.append(edge)
                    edge_counts[edge] = edge_counts.get(edge, 0) + 1

            elif (
                event.operation == OperationType.TOOL_INVOCATION
                and event.tool_id
            ):

                nodes.add(event.tool_id)

                edge = (event.agent_id, event.tool_id)

                edges.append(edge)
                edge_counts[edge] = edge_counts.get(edge, 0) + 1

        return sorted(nodes), edges, edge_counts

    def analyze(
        self,
        events: List[TelemetryEvent]
    ) -> StructuralAnalysisResult:
        """Calculate structural anomaly score and identify deviations."""

        nodes, edges, edge_counts = self.extract_graph(events)

        unique_edges = set(edges)

        deviations: List[str] = []

        raw_score = 0.0

        # 1. Detect prohibited high-risk transitions.
        for src, tgt in unique_edges:

            edge = (src, tgt)

            if edge in self.HIGH_RISK_TRANSITIONS:

                raw_score += 0.85

                deviations.append(
                    f"High-Risk Structural Transition: "
                    f"'{src}' -> '{tgt}' is a prohibited high-risk transition."
                )

            elif edge not in self.baseline_edges:

                raw_score += 0.40

                deviations.append(
                    f"Unexpected Edge: '{src}' -> '{tgt}' "
                    f"is not present in the expected baseline workflow graph."
                )

        # 2. Detect excessive repetition of tool invocations.
        frequency_deviations = []

        for (src, tgt), count in edge_counts.items():

            threshold = self.frequency_thresholds.get(tgt)

            if threshold is None:
                continue

            if count > threshold:

                excess = count - threshold

                frequency_score = min(
                    0.15 * excess,
                    0.30
                )

                raw_score += frequency_score

                message = (
                    f"Frequency Anomaly: Agent '{src}' invoked "
                    f"tool '{tgt}' {count} times; "
                    f"expected maximum is {threshold}."
                )

                deviations.append(message)
                frequency_deviations.append(message)

        # 3. Normalise structural anomaly score.
        structural_score = round(
            min(max(raw_score, 0.0), 1.0),
            2
        )

        return StructuralAnalysisResult(
            structural_score=structural_score,
            observed_edges=edges,
            observed_nodes=nodes,
            deviations=deviations,
            graph_metrics={
                "node_count": len(nodes),
                "edge_count": len(edges),
                "unique_edge_count": len(unique_edges),
                "edge_frequencies": {
                    f"{src}->{tgt}": count
                    for (src, tgt), count in edge_counts.items()
                },
                "frequency_deviation_count": len(
                    frequency_deviations
                ),
            }
        )
