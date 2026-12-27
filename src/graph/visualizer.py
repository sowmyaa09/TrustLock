"""M2M Graph Visualizer.

Renders NetworkX directed interaction graphs to high-resolution PNG images
with distinct styling for Agents, Tools, and Blocked security events.
"""

import os
import textwrap
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx


class GraphVisualizer:
    """Renders M2M interaction graphs into PNG visualizations."""

    @staticmethod
    def render(
        G: nx.DiGraph,
        filepath: str,
        title: str = None
    ) -> None:
        """Render DiGraph into a readable high-resolution PNG."""

        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

        fig, ax = plt.subplots(figsize=(12, 7.5), dpi=300)

        background = "#f8fafc"
        fig.patch.set_facecolor(background)
        ax.set_facecolor(background)

        # 1. Separate agents and tools
        agent_nodes = sorted([
            n for n, d in G.nodes(data=True)
            if d.get("node_type") == "agent"
        ])

        tool_nodes = sorted([
            n for n, d in G.nodes(data=True)
            if d.get("node_type") == "tool"
        ])

        # 2. Position nodes with adequate spacing
        pos = {}

        def vertical_positions(nodes):
            if len(nodes) == 1:
                return [0.5]

            if len(nodes) == 0:
                return []

            return [
                0.80 - i * (0.60 / (len(nodes) - 1))
                for i in range(len(nodes))
            ]

        for node, y in zip(
            agent_nodes, vertical_positions(agent_nodes)
        ):
            pos[node] = (0.20, y)

        for node, y in zip(
            tool_nodes, vertical_positions(tool_nodes)
        ):
            pos[node] = (0.80, y)

        # Handle any unexpected node types
        remaining = [
            n for n in G.nodes()
            if n not in pos
        ]

        for node, y in zip(
            remaining, vertical_positions(remaining)
        ):
            pos[node] = (0.50, y)

        # 3. Separate blocked and normal nodes
        normal_agents = [
            n for n in agent_nodes
            if not G.nodes[n].get("is_blocked", False)
        ]

        normal_tools = [
            n for n in tool_nodes
            if not G.nodes[n].get("is_blocked", False)
        ]

        blocked_nodes = [
            n for n in G.nodes()
            if G.nodes[n].get("is_blocked", False)
        ]

        # 4. Separate normal and blocked edges
        normal_edges = [
            (u, v)
            for u, v, d in G.edges(data=True)
            if not d.get("has_blocked", False)
        ]

        blocked_edges = [
            (u, v)
            for u, v, d in G.edges(data=True)
            if d.get("has_blocked", False)
        ]

        # Draw permitted interactions
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=normal_edges,
            edge_color="#475569",
            width=2.0,
            arrowsize=18,
            connectionstyle="arc3,rad=0.08",
            min_source_margin=25,
            min_target_margin=25,
            ax=ax
        )

        # Draw blocked interactions
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=blocked_edges,
            edge_color="#dc2626",
            style="dashed",
            width=3.0,
            arrowsize=22,
            connectionstyle="arc3,rad=0.08",
            min_source_margin=25,
            min_target_margin=25,
            ax=ax
        )

        # 5. Draw nodes
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=normal_agents,
            node_color="#1e40af",
            node_shape="o",
            node_size=2100,
            ax=ax
        )

        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=normal_tools,
            node_color="#0d9488",
            node_shape="s",
            node_size=2300,
            ax=ax
        )

        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=blocked_nodes,
            node_color="#dc2626",
            node_shape="s",
            node_size=2400,
            ax=ax
        )

        # 6. Draw labels OUTSIDE the nodes
        # This prevents long names from being clipped.
        for node, (x, y) in pos.items():

            label = str(
                G.nodes[node].get("label", node)
            )

            ax.text(
                x,
                y - 0.075,
                label,
                fontsize=9,
                fontweight="bold",
                color="#0f172a",
                horizontalalignment="center",
                verticalalignment="top",
                bbox=dict(
                    facecolor=background,
                    edgecolor="none",
                    pad=2
                )
            )

        # 7. Draw interaction counts and blocked labels
        normal_labels = {}
        blocked_labels = {}

        for u, v, data in G.edges(data=True):

            if data.get("has_blocked", False):
                blocked_labels[(u, v)] = "BLOCKED"

            elif data.get("weight", 1) > 1:
                normal_labels[(u, v)] = (
                    f"x{data['weight']}"
                )

        if normal_labels:
            nx.draw_networkx_edge_labels(
                G,
                pos,
                edge_labels=normal_labels,
                font_size=9,
                font_color="#334155",
                rotate=False,
                ax=ax
            )

        if blocked_labels:
            nx.draw_networkx_edge_labels(
                G,
                pos,
                edge_labels=blocked_labels,
                font_size=9,
                font_color="#dc2626",
                font_weight="bold",
                rotate=False,
                ax=ax
            )

        # 8. Place legend ABOVE the graph
        legend_handles = [
            mpatches.Patch(
                color="#1e40af",
                label="Agent Node"
            ),
            mpatches.Patch(
                color="#0d9488",
                label="Tool Node"
            ),
            mpatches.Patch(
                color="#dc2626",
                label="Blocked Node / Interaction"
            )
        ]

        ax.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.18),
            ncol=3,
            frameon=True,
            facecolor="white",
            edgecolor="#cbd5e1",
            fontsize=9
        )

        # 9. Add report-friendly title
        full_title = (
            title
            or G.graph.get(
                "scenario_label",
                "M2M Interaction Graph"
            )
        )

        wrapped_title = textwrap.fill(
            f"TrustLock Graph: {full_title}",
            width=85
        )

        fig.suptitle(
            wrapped_title,
            fontsize=14,
            fontweight="bold",
            color="#0f172a",
            y=0.97
        )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        fig.subplots_adjust(
            left=0.06,
            right=0.94,
            top=0.78,
            bottom=0.10
        )

        # 10. Save high-resolution graph
        fig.savefig(
            filepath,
            dpi=300,
            bbox_inches="tight",
            facecolor=fig.get_facecolor()
        )

        plt.close(fig)