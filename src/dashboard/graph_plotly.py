"""Plotly interactive visualization for TrustLock NetworkX interaction graphs."""

from typing import Dict, List, Optional, Tuple

import networkx as nx
import plotly.graph_objects as go


def _compute_layout(G: nx.DiGraph) -> Dict[str, Tuple[float, float]]:
    """Compute a clean deterministic layout separating agents and tools."""
    agent_nodes = sorted(
        n for n, d in G.nodes(data=True) if d.get("node_type") == "agent"
    )
    tool_nodes = sorted(
        n for n, d in G.nodes(data=True) if d.get("node_type") == "tool"
    )
    other_nodes = sorted(
        n for n in G.nodes() if n not in agent_nodes and n not in tool_nodes
    )

    if other_nodes or (not agent_nodes and not tool_nodes):
        spring_pos = nx.spring_layout(G, seed=42)
        return {k: (float(v[0]), float(v[1])) for k, v in spring_pos.items()}

    pos: Dict[str, Tuple[float, float]] = {}

    # Place planner_agent at far left if present, workers in middle-left, tools on right.
    primary_agents = [n for n in agent_nodes if n == "planner_agent"]
    secondary_agents = [n for n in agent_nodes if n != "planner_agent"]

    if primary_agents and secondary_agents:
        pos["planner_agent"] = (0.05, 0.5)
        for idx, agent in enumerate(secondary_agents):
            y_pos = 1.0 - (idx + 1) * (1.0 / (len(secondary_agents) + 1))
            pos[agent] = (0.42, y_pos)
    else:
        for idx, agent in enumerate(agent_nodes):
            y_pos = 1.0 - (idx + 1) * (1.0 / (len(agent_nodes) + 1))
            pos[agent] = (0.2, y_pos)

    for idx, tool in enumerate(tool_nodes):
        y_pos = 1.0 - (idx + 1) * (1.0 / (len(tool_nodes) + 1))
        pos[tool] = (0.88, y_pos)

    return pos


def build_interaction_figure(
    G: Optional[nx.DiGraph],
    title: str = "M2M Agent Interaction Graph",
) -> Optional[go.Figure]:
    """Convert an actual NetworkX DiGraph into a dark-themed Plotly Figure."""
    if G is None or G.number_of_nodes() == 0:
        return None

    pos = _compute_layout(G)
    fig = go.Figure()

    normal_edge_x: List[Optional[float]] = []
    normal_edge_y: List[Optional[float]] = []
    blocked_edge_x: List[Optional[float]] = []
    blocked_edge_y: List[Optional[float]] = []

    mid_x: List[float] = []
    mid_y: List[float] = []
    mid_hover: List[str] = []
    mid_colors: List[str] = []

    annotations = []

    for src, dst, attrs in G.edges(data=True):
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        has_blocked = bool(attrs.get("has_blocked", False))
        weight = attrs.get("weight", 1)
        ops = ", ".join(attrs.get("operations", [])) or "-"
        caps = ", ".join(attrs.get("requested_capabilities", [])) or "-"
        outcomes = ", ".join(attrs.get("outcomes", [])) or "-"

        hover_text = (
            f"<b>{src} → {dst}</b><br>"
            f"Interactions (weight): {weight}<br>"
            f"Operations: {ops}<br>"
            f"Capabilities: {caps}<br>"
            f"Outcomes: {outcomes}<br>"
            f"Blocked Count: {attrs.get('blocked_count', 0)}"
        )

        if has_blocked:
            blocked_edge_x.extend([x0, x1, None])
            blocked_edge_y.extend([y0, y1, None])
            edge_color = "#EF4444"
        else:
            normal_edge_x.extend([x0, x1, None])
            normal_edge_y.extend([y0, y1, None])
            edge_color = "#64748B"

        # Arrow annotation pointing toward destination node
        dx = x1 - x0
        dy = y1 - y0
        ax_pos = x0 + 0.14 * dx
        ay_pos = y0 + 0.14 * dy
        bx_pos = x0 + 0.86 * dx
        by_pos = y0 + 0.86 * dy

        annotations.append(
            dict(
                x=bx_pos,
                y=by_pos,
                ax=ax_pos,
                ay=ay_pos,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=3,
                arrowsize=1.3,
                arrowwidth=2.2 if has_blocked else 1.6,
                arrowcolor=edge_color,
            )
        )

        mx = (x0 + x1) / 2.0
        my = (y0 + y1) / 2.0
        mid_x.append(mx)
        mid_y.append(my)
        mid_hover.append(hover_text)
        mid_colors.append(edge_color)

        if has_blocked or weight > 1:
            label = "BLOCKED" if has_blocked else f"x{weight}"
            annotations.append(
                dict(
                    x=mx,
                    y=my + 0.03,
                    text=label,
                    showarrow=False,
                    font=dict(
                        size=11,
                        color="#FCA5A5" if has_blocked else "#CBD5E1",
                    ),
                    bgcolor="rgba(15, 23, 42, 0.85)",
                    bordercolor="#EF4444" if has_blocked else "#334155",
                    borderpad=3,
                )
            )

    if normal_edge_x:
        fig.add_trace(
            go.Scatter(
                x=normal_edge_x,
                y=normal_edge_y,
                mode="lines",
                line=dict(width=2, color="#64748B"),
                hoverinfo="none",
                name="Normal Edge",
            )
        )

    if blocked_edge_x:
        fig.add_trace(
            go.Scatter(
                x=blocked_edge_x,
                y=blocked_edge_y,
                mode="lines",
                line=dict(width=2.8, color="#EF4444", dash="dash"),
                hoverinfo="none",
                name="Blocked Edge",
            )
        )

    if mid_x:
        fig.add_trace(
            go.Scatter(
                x=mid_x,
                y=mid_y,
                mode="markers",
                marker=dict(size=10, color=mid_colors, opacity=0.01),
                hoverinfo="text",
                hovertext=mid_hover,
                showlegend=False,
            )
        )

    # Group nodes into Normal Agent, Normal Tool, and Blocked Node
    groups = [
        (
            "Agent Node",
            [
                n for n, d in G.nodes(data=True)
                if d.get("node_type") == "agent" and not d.get("is_blocked", False)
            ],
            "#0EA5E9",
            "circle",
            36,
        ),
        (
            "Tool Node",
            [
                n for n, d in G.nodes(data=True)
                if d.get("node_type") == "tool" and not d.get("is_blocked", False)
            ],
            "#14B8A6",
            "square",
            34,
        ),
        (
            "Blocked Node",
            [
                n for n, d in G.nodes(data=True)
                if d.get("is_blocked", False)
            ],
            "#EF4444",
            "diamond",
            38,
        ),
    ]

    for group_name, node_list, color, symbol, size in groups:
        if not node_list:
            continue

        node_x = [pos[n][0] for n in node_list]
        node_y = [pos[n][1] for n in node_list]
        node_labels = [G.nodes[n].get("label", n) for n in node_list]
        node_hovers = []

        for n in node_list:
            attrs = G.nodes[n]
            ops = ", ".join(attrs.get("operation_types", [])) or "-"
            node_hovers.append(
                f"<b>{n}</b><br>"
                f"Type: {attrs.get('node_type', 'unknown')}<br>"
                f"Blocked: {attrs.get('is_blocked', False)}<br>"
                f"Interactions: {attrs.get('interaction_count', 0)}<br>"
                f"Successful: {attrs.get('successful_count', 0)} | "
                f"Blocked Count: {attrs.get('blocked_count', 0)}<br>"
                f"Incoming: {attrs.get('incoming_count', 0)} | "
                f"Outgoing: {attrs.get('outgoing_count', 0)}<br>"
                f"Operations: {ops}"
            )

        fig.add_trace(
            go.Scatter(
                x=node_x,
                y=node_y,
                mode="markers+text",
                marker=dict(
                    size=size,
                    color=color,
                    symbol=symbol,
                    line=dict(width=2, color="#F8FAFC"),
                ),
                text=node_labels,
                textposition="bottom center",
                textfont=dict(size=12, color="#E2E8F0"),
                hoverinfo="text",
                hovertext=node_hovers,
                name=group_name,
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#F1F5F9")),
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0F172A",
        font=dict(color="#E2E8F0"),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(15, 23, 42, 0.8)",
            bordercolor="#1E293B",
            borderwidth=1,
        ),
        margin=dict(l=20, r=20, t=60, b=30),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[-0.12, 1.05],
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[-0.12, 1.12],
        ),
        annotations=annotations,
        height=470,
    )

    return fig
