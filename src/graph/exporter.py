
"""M2M Graph Exporter & GIN Feature Extractor."""

import os
import json
from typing import Dict, Any, Optional

import networkx as nx


class GraphExporter:
    """Export interaction graphs and extract GIN-compatible features."""

    NODE_FEATURE_DIM = 12
    EDGE_FEATURE_DIM = 4

    @staticmethod
    def export_json(G: nx.DiGraph, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

        data = nx.node_link_data(G)

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)

    @staticmethod
    def export_graphml(G: nx.DiGraph, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

        G_clean = nx.DiGraph()
        G_clean.graph.update({
            k: str(v) for k, v in G.graph.items()
            if v is not None
        })

        for node, attrs in G.nodes(data=True):
            clean = {
                k: json.dumps(v, default=str)
                if isinstance(v, (list, dict))
                else str(v) if v is None else v
                for k, v in attrs.items()
            }
            G_clean.add_node(node, **clean)

        for src, dst, attrs in G.edges(data=True):
            clean = {
                k: json.dumps(v, default=str)
                if isinstance(v, (list, dict))
                else str(v) if v is None else v
                for k, v in attrs.items()
            }
            G_clean.add_edge(src, dst, **clean)

        nx.write_graphml(G_clean, filepath)

    @staticmethod
    def to_gin_data(
        G: nx.DiGraph,
        scenario_label: str = "NORMAL",
        variation_index: Optional[int] = None
    ) -> Dict[str, Any]:

        label_map = {
            "NORMAL": 0,
            "BENIGN_DRIFT": 1,
            "SUSPICIOUS_EXPLOITATION": 2,
        }

        if scenario_label not in label_map:
            raise ValueError(f"Unknown scenario label: {scenario_label}")

        nodes = sorted(G.nodes())

        node_mapping = {
            node: index for index, node in enumerate(nodes)
        }

        x = []

        for node in nodes:
            attrs = G.nodes[node]

            interactions = float(attrs.get("interaction_count", 0))
            successful = float(attrs.get("successful_count", 0))
            blocked = float(attrs.get("blocked_count", 0))
            incoming = float(attrs.get("incoming_count", 0))
            outgoing = float(attrs.get("outgoing_count", 0))

            success_ratio = successful / interactions if interactions else 0.0
            blocked_ratio = blocked / interactions if interactions else 0.0

            operations = attrs.get("operation_types", [])
            operation_diversity = len(set(operations))

            intervals = attrs.get("interaction_intervals", [])
            average_interval = (
                sum(intervals) / len(intervals)
                if intervals else 0.0
            )

            x.append([
                float(attrs.get("node_type") == "agent"),
                float(attrs.get("node_type") == "tool"),
                float(attrs.get("is_blocked", False)),
                interactions,
                successful,
                blocked,
                incoming,
                outgoing,
                success_ratio,
                blocked_ratio,
                float(operation_diversity),
                float(average_interval),
            ])

        src_list = []
        dst_list = []
        edge_attr = []

        for src, dst, attrs in G.edges(data=True):
            src_list.append(node_mapping[src])
            dst_list.append(node_mapping[dst])

            edge_attr.append([
                float(attrs.get("weight", 1)),
                float(attrs.get("has_blocked", False)),
                float(attrs.get("success_count", 0)),
                float(attrs.get("blocked_count", 0)),
            ])

        operations = sorted({
            operation
            for _, _, attrs in G.edges(data=True)
            for operation in attrs.get("operations", [])
        })

        interaction_summary = {
            "unique_operations": operations,
            "total_interactions": sum(
                attrs.get("weight", 1)
                for _, _, attrs in G.edges(data=True)
            ),
            "blocked_interactions": sum(
                attrs.get("blocked_count", 0)
                for _, _, attrs in G.edges(data=True)
            ),
            "agent_count": sum(
                attrs.get("node_type") == "agent"
                for _, attrs in G.nodes(data=True)
            ),
            "tool_count": sum(
                attrs.get("node_type") == "tool"
                for _, attrs in G.nodes(data=True)
            ),
        }

        return {
            "scenario_label": scenario_label,
            "variation_index": variation_index,
            "y": label_map[scenario_label],
            "node_mapping": node_mapping,
            "x": x,
            "edge_index": [src_list, dst_list],
            "edge_attr": edge_attr,
            "num_nodes": len(nodes),
            "num_edges": len(src_list),
            "node_feature_dim": GraphExporter.NODE_FEATURE_DIM,
            "edge_feature_dim": GraphExporter.EDGE_FEATURE_DIM,
            "interaction_summary": interaction_summary,
        }
