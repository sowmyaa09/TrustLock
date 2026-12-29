"""TrustLock — Zero-Trust Real-Time Telemetry Demonstration Dashboard.

Run from the TrustLock project root:
    streamlit run app.py
"""

import sys
from pathlib import Path
from typing import Any, Dict, List

import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.backend_adapter import (  # noqa: E402
    SCENARIO_DEFINITIONS,
    execute_scenario,
    inspect_backend_status,
)
from src.dashboard.graph_plotly import build_interaction_figure  # noqa: E402


STATE_STYLES: Dict[str, Dict[str, str]] = {
    "NORMAL": {
        "color": "#10B981",
        "bg": "rgba(16, 185, 129, 0.12)",
        "border": "#10B981",
        "label": "NORMAL",
        "subtitle": "Expected agent delegation and authorized tool activity.",
    },
    "BENIGN_DRIFT": {
        "color": "#F59E0B",
        "bg": "rgba(245, 158, 11, 0.12)",
        "border": "#F59E0B",
        "label": "BENIGN_DRIFT",
        "subtitle": "Structural variance without malicious payload; context realignment.",
    },
    "SUSPICIOUS_EXPLOITATION": {
        "color": "#EF4444",
        "bg": "rgba(239, 68, 68, 0.14)",
        "border": "#EF4444",
        "label": "SUSPICIOUS_EXPLOITATION",
        "subtitle": "Corroborated exploitation attempt; capability revocation enforced.",
    },
}


st.set_page_config(
    page_title="TrustLock | Zero-Trust M2M Telemetry",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0B1120;
            color: #E2E8F0;
        }
        [data-testid="stSidebar"] {
            background-color: #0F172A;
            border-right: 1px solid #1E293B;
        }
        .tl-header {
            background: linear-gradient(135deg, #0F172A 0%, #111C33 100%);
            border: 1px solid #1E293B;
            border-left: 4px solid #06B6D4;
            border-radius: 10px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1rem;
        }
        .tl-title {
            font-size: 1.65rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
            letter-spacing: 0.01em;
        }
        .tl-subtitle {
            font-size: 0.94rem;
            color: #94A3B8;
            margin-top: 0.3rem;
            margin-bottom: 0;
        }
        .tl-card {
            background-color: #111827;
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.75rem;
        }
        .tl-card-title {
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.35rem;
        }
        .tl-card-value {
            font-size: 1.25rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .tl-badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
        }
        .tl-status-banner {
            border-radius: 10px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }
        .tl-section-heading {
            font-size: 1.15rem;
            font-weight: 700;
            color: #F1F5F9;
            border-bottom: 1px solid #1E293B;
            padding-bottom: 0.4rem;
            margin-top: 0.6rem;
            margin-bottom: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_state_badge(state: str) -> str:
    style = STATE_STYLES.get(
        state,
        {
            "color": "#94A3B8",
            "bg": "rgba(148, 163, 184, 0.14)",
            "border": "#64748B",
            "label": state or "UNKNOWN",
        },
    )
    return (
        f"<span class='tl-badge' style='color:{style['color']}; "
        f"background:{style['bg']}; border:1px solid {style['border']};'>"
        f"{style['label']}</span>"
    )


def _build_probability_chart(
    probabilities: Dict[str, float],
    title: str,
) -> go.Figure:
    classes = ["NORMAL", "BENIGN_DRIFT", "SUSPICIOUS_EXPLOITATION"]
    ordered_classes = [c for c in classes if c in probabilities] + [
        c for c in probabilities if c not in classes
    ]
    values = [float(probabilities[c]) for c in ordered_classes]

    color_map = {
        "NORMAL": "#10B981",
        "BENIGN_DRIFT": "#F59E0B",
        "SUSPICIOUS_EXPLOITATION": "#EF4444",
    }
    colors = [color_map.get(c, "#06B6D4") for c in ordered_classes]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=ordered_classes,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#1E293B", width=1)),
            text=[f"{v:.4f}" for v in values],
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=12),
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#F1F5F9")),
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0F172A",
        font=dict(color="#E2E8F0"),
        xaxis=dict(
            range=[0, 1.15],
            title="Probability",
            gridcolor="#1E293B",
            zeroline=False,
        ),
        yaxis=dict(autorange="reversed", gridcolor="#1E293B"),
        margin=dict(l=10, r=30, t=42, b=30),
        height=240,
    )
    return fig


def _render_system_overview(
    backend_status: Dict[str, Any],
    run_data: Dict[str, Any] | None,
) -> None:
    st.markdown(
        "<div class='tl-section-heading'>1. System Overview & Backend Readiness</div>",
        unsafe_allow_html=True,
    )

    col_arch, col_ready = st.columns([1.35, 1.0])

    with col_arch:
        st.markdown(
            """
            <div class='tl-card'>
                <div class='tl-card-title'>TrustLock Architecture Pipeline</div>
                <p style='margin:0; color:#CBD5E1; line-height:1.55;'>
                    <b>1. Telemetry Collection:</b> <code>TelemetryLogger</code> captures structured
                    <code>TelemetryEvent</code> records with UTC &amp; monotonic timestamps.<br>
                    <b>2. Dynamic Graph Construction:</b> <code>M2MGraphBuilder</code> builds a directed
                    NetworkX graph and <code>GraphExporter</code> extracts node/edge features.<br>
                    <b>3. Dual-Path Evaluation:</b> <code>StructuralAnalyzer</code>,
                    TF-IDF semantic classifier, symbolic rules, and 3-layer <code>TrustLockGIN</code>
                    feed <code>RiskEngine</code>.<br>
                    <b>4. Zero-Trust Enforcement:</b> <code>MockTools</code> +
                    <code>AuthorizationManager</code> enforce static policies and session capability revocations.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_ready:
        policy_ok = backend_status.get("policy_loaded", False)
        tfidf_ok = (
            backend_status.get("semantic_model_exists", False)
            and backend_status.get("semantic_model_integrity_ok", False)
        )
        gin_ok = (
            backend_status.get("gin_checkpoint_exists", False)
            and backend_status.get("gin_checkpoint_integrity_ok", False)
        )
        import_ok = backend_status.get("backend_import_ok", False)

        def _status_line(ok: bool, label: str, detail: str) -> str:
            dot_color = "#10B981" if ok else "#EF4444"
            state_txt = "READY" if ok else "UNAVAILABLE"
            return (
                f"<div style='display:flex; justify-content:space-between; margin-bottom:0.4rem;'>"
                f"<span><span style='color:{dot_color};'>●</span> <b>{label}</b></span>"
                f"<span style='color:{dot_color}; font-size:0.82rem;'>{state_txt} ({detail})</span>"
                f"</div>"
            )

        st.markdown(
            "<div class='tl-card'>"
            "<div class='tl-card-title'>Backend Component Status</div>"
            + _status_line(import_ok, "Core Backend Modules", "src.*")
            + _status_line(policy_ok, "Capability Policy", "config/capabilities.json")
            + _status_line(tfidf_ok, "TF-IDF Semantic Model", backend_status.get("semantic_model_name", "trustlock_tfidf_clean_v3.joblib"))
            + _status_line(gin_ok, f"GIN Checkpoint ({backend_status.get('gin_version', 'v5').upper()})", backend_status.get("gin_checkpoint_name", "trustlock_gin_clean_v5.pth"))
            + "</div>",
            unsafe_allow_html=True,
        )

    if not backend_status.get("backend_import_ok", True):
        st.error(
            f"Backend import check failed: {backend_status.get('backend_import_error')}"
        )
    if backend_status.get("policy_error"):
        st.warning(f"Policy load warning: {backend_status['policy_error']}")
    if backend_status.get("semantic_model_integrity_error"):
        st.error(
            "TF-IDF model integrity check failed: "
            + backend_status["semantic_model_integrity_error"]
        )
    if backend_status.get("gin_checkpoint_integrity_error"):
        st.error(
            "GIN checkpoint integrity check failed: "
            + backend_status["gin_checkpoint_integrity_error"]
        )
    if not backend_status.get("gin_version_supported", True):
        st.error(f"Unsupported TRUSTLOCK_GIN_VERSION: {backend_status.get('gin_version')!r}")

    if run_data and run_data.get("ok"):
        result = run_data["result"]
        final_risk = result["final_risk"]
        state = final_risk["state"]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Active Scenario", result["scenario_type"])
        k2.metric("Session ID", result["session_id"])
        k3.metric("Events Logged", result["events_logged"])
        k4.metric("Workflow Status", result["workflow_status"])
        k5.metric("Revoked Capabilities", len(result["revoked_capabilities"]))

        st.markdown(
            f"<div class='tl-card'><b>Latest Run Classification:</b> "
            f"{_render_state_badge(state)} &nbsp;|&nbsp; "
            f"<b>Action:</b> <code>{final_risk['action']}</code> &nbsp;|&nbsp; "
            f"<b>Decision mode:</b> <code>{final_risk.get('decision_mode', 'UNKNOWN')}</code> &nbsp;|&nbsp; "
            f"<b>Variation Index:</b> <code>{result['variation_index']}</code></div>",
            unsafe_allow_html=True,
        )


def _render_risk_classification(run_data: Dict[str, Any]) -> None:
    st.markdown(
        "<div class='tl-section-heading'>2. Risk Classification & Structural Analysis</div>",
        unsafe_allow_html=True,
    )

    result = run_data["result"]
    final_risk = result["final_risk"]
    structural = result["structural_analysis"]
    state = final_risk["state"]
    style = STATE_STYLES.get(state, STATE_STYLES["NORMAL"])

    st.markdown(
        f"""
        <div class='tl-status-banner' style='background:{style["bg"]}; border:1px solid {style["border"]};'>
            <div style='display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:0.5rem;'>
                <div>
                    <span style='font-size:0.8rem; text-transform:uppercase; letter-spacing:0.06em; color:#CBD5E1;'>
                        Final Neuro-Symbolic Decision
                    </span><br>
                    <span style='font-size:1.35rem; font-weight:700; color:{style["color"]};'>
                        {state}
                    </span>
                    <span style='color:#E2E8F0; font-size:0.95rem;'> — {style["subtitle"]}</span>
                </div>
                <div>
                    <span style='font-size:0.8rem; color:#CBD5E1;'>Enforcement Action</span><br>
                    <code style='font-size:1rem; color:#F8FAFC;'>{final_risk["action"]}</code>
                </div>
            </div>
            <p style='margin:0.65rem 0 0 0; color:#E2E8F0; font-size:0.92rem;'>
                <b>Rationale:</b> {final_risk["reason"]}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    structural_score_val = final_risk.get("structural_score")
    structural_score_str = f"{structural_score_val:.2f}" if isinstance(structural_score_val, (int, float)) else "N/A"
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Structural Score", structural_score_str)
    m2.metric("Semantic Confidence", f"{final_risk['semantic_score']:.2f}")
    m3.metric("GIN Confidence", f"{final_risk['gin_confidence']:.2f}")
    m4.metric("Supporting Signals", f"{final_risk['supporting_signal_count']} / 3")

    col_signals, col_struct = st.columns(2)

    with col_signals:
        st.subheader("Evidence Corroboration Breakdown")
        supporting = final_risk.get("supporting_signals", {})
        signal_rows = [
            {
                "Signal": "Strong Structural Evidence (>= 0.70)",
                "Active": bool(final_risk.get("strong_structural_evidence", False)),
                "Detail": f"structural_score = {structural_score_str}",
            },
            {
                "Signal": "Symbolic Threat Keyword Alert",
                "Active": bool(final_risk.get("keyword_alert", False)),
                "Detail": (
                    ", ".join(final_risk.get("matched_threats", [])) or "None matched"
                ),
            },
            {
                "Signal": "TF-IDF Semantic Suspicious (>= 0.80)",
                "Active": bool(supporting.get("semantic", False)),
                "Detail": (
                    f"{final_risk.get('semantic_prediction', 'UNKNOWN')} "
                    f"({final_risk.get('semantic_score', 0.0):.4f})"
                ),
            },
            {
                "Signal": "GIN Graph Suspicious (>= 0.70)",
                "Active": bool(supporting.get("gin", False)),
                "Detail": (
                    f"{final_risk.get('gin_prediction') or 'UNAVAILABLE'} "
                    f"({final_risk.get('gin_confidence', 0.0):.4f})"
                ),
            },
        ]
        st.dataframe(signal_rows, use_container_width=True, hide_index=True)

    with col_struct:
        st.subheader("StructuralAnalyzer Deviations & Metrics")
        deviations = structural.deviations if structural is not None else []
        if deviations:
            for item in deviations:
                st.warning(item)
        else:
            st.success("No structural workflow deviations detected.")

        metrics = structural.graph_metrics if structural is not None else {}
        if metrics:
            st.json(metrics)


def _render_model_predictions(run_data: Dict[str, Any]) -> None:
    st.markdown(
        "<div class='tl-section-heading'>3. Semantic (TF-IDF) & Graph (GIN) Predictions</div>",
        unsafe_allow_html=True,
    )

    result = run_data["result"]
    final_risk = result["final_risk"]

    sem_pred = final_risk.get("semantic_prediction", "UNKNOWN")
    sem_conf = float(final_risk.get("semantic_score", 0.0))
    sem_probs = final_risk.get("semantic_probabilities", {})

    gin_avail = bool(final_risk.get("gin_available", False))
    gin_pred = final_risk.get("gin_prediction")
    gin_conf = float(final_risk.get("gin_confidence", 0.0))
    gin_probs = final_risk.get("gin_probabilities", {})

    # Explicitly surface agreement or divergence (e.g., GIN predicting NORMAL on suspicious scenario)
    final_state = final_risk["state"]
    if final_risk.get("decision_mode") == "FAIL_SAFE":
        st.error(
            "RiskEngine entered FAIL_SAFE because required detector output or "
            "input validation failed; the sensitive capability was revoked."
        )
    elif final_risk.get("decision_mode") == "POLICY_ENFORCED":
        st.warning(
            "A hard authorization denial determined the enforcement action; "
            "model predictions cannot override it."
        )
    elif gin_avail and gin_pred and gin_pred != final_state:
        st.info(
            f"**Model Divergence Observed (Actual Backend Output):** "
            f"GIN predicted `{gin_pred}` ({gin_conf:.4f}) on the pre-decision graph, "
            f"while TF-IDF predicted `{sem_pred}` ({sem_conf:.4f}) and RiskEngine "
            f"classified the session as `{final_state}` via neuro-symbolic corroboration."
        )
    elif not gin_avail:
        st.warning(
            "GIN inference was unavailable or fell back for this run. "
            "Review the detector status and decision mode before interpreting the result."
        )

    col_sem, col_gin = st.columns(2)

    with col_sem:
        st.markdown(
            f"<div class='tl-card'>"
            f"<div class='tl-card-title'>TF-IDF Semantic Classifier</div>"
            f"<div style='display:flex; justify-content:space-between; align-items:center;'>"
            f"{_render_state_badge(sem_pred)}"
            f"<span style='font-size:1.1rem; font-weight:700;'>Confidence: {sem_conf:.4f}</span>"
            f"</div></div>",
            unsafe_allow_html=True,
        )

        if not run_data.get("semantic_model_loaded", False):
            st.warning(
                "Semantic model file (`models/trustlock_tfidf_clean_v3.joblib`) was not loaded."
            )

        if sem_probs:
            st.plotly_chart(
                _build_probability_chart(sem_probs, "TF-IDF Class Probabilities"),
                use_container_width=True,
            )
            st.dataframe(
                [
                    {"Class": k, "Probability": round(float(v), 4)}
                    for k, v in sem_probs.items()
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No TF-IDF probability distribution was returned by RiskEngine.")

    with col_gin:
        gin_version = str(final_risk.get("gin_version", "v5")).upper()
        gin_label = gin_pred if gin_pred else "UNAVAILABLE"
        st.markdown(
            f"<div class='tl-card'>"
            f"<div class='tl-card-title'>Graph Isomorphism Network (GIN {gin_version}, pre-decision)</div>"
            f"<div style='display:flex; justify-content:space-between; align-items:center;'>"
            f"{_render_state_badge(gin_label)}"
            f"<span style='font-size:1.1rem; font-weight:700;'>Confidence: {gin_conf:.4f}</span>"
            f"</div></div>",
            unsafe_allow_html=True,
        )

        if not run_data.get("gin_model_loaded", False):
            st.warning(
                "GIN checkpoint was not loaded."
            )

        if gin_avail and gin_probs:
            st.plotly_chart(
                _build_probability_chart(gin_probs, "GIN Class Probabilities"),
                use_container_width=True,
            )
            st.dataframe(
                [
                    {"Class": k, "Probability": round(float(v), 4)}
                    for k, v in gin_probs.items()
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info(
                "GIN probabilities are unavailable for this run "
                "(e.g., missing checkpoint or fewer than 2 pre-decision graph nodes)."
            )


def _render_interaction_graph(run_data: Dict[str, Any]) -> None:
    st.markdown(
        "<div class='tl-section-heading'>4. Agent Interaction Graph (NetworkX + Plotly)</div>",
        unsafe_allow_html=True,
    )

    if run_data.get("graph_error"):
        st.error(run_data["graph_error"])
        return

    graph_scope = st.radio(
        "Graph Scope",
        options=[
            "Full Session Graph (all logged events)",
            "Pre-Decision Graph (events before RISK_EVALUATION — GIN input)",
        ],
        horizontal=True,
        key="graph_scope_selector",
    )

    use_pre = graph_scope.startswith("Pre-Decision")
    graph = run_data["pre_graph"] if use_pre else run_data["full_graph"]
    summary = (
        run_data["pre_graph_summary"] if use_pre else run_data["full_graph_summary"]
    )

    if graph is None or graph.number_of_nodes() == 0:
        st.warning("No graph nodes were generated from the current telemetry events.")
        return

    fig = build_interaction_figure(
        graph,
        title=(
            "Pre-Decision M2M Interaction Graph"
            if use_pre
            else "Full Session M2M Interaction Graph"
        ),
    )

    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Graph visualization could not be rendered.")

    g1, g2, g3, g4, g5 = st.columns(5)
    g1.metric("Total Nodes", summary.get("node_count", 0))
    g2.metric("Total Edges", summary.get("edge_count", 0))
    g3.metric("Agent Nodes", summary.get("agent_count", 0))
    g4.metric("Tool Nodes", summary.get("tool_count", 0))
    g5.metric("Blocked Edges", summary.get("blocked_interaction_count", 0))

    with st.expander("Graph Summary & Model Input Metadata"):
        st.write("**NetworkX Graph Summary (`M2MGraphBuilder.get_graph_summary`):**")
        st.json(summary)
        gin_version = run_data["result"]["final_risk"].get("gin_version", "v5")
        if gin_version in ("v5", "v6"):
            from src.ml.v5_features import FEATURE_SCHEMA, NODE_DIM
        elif gin_version == "v7":
            from src.ml.v7_features import FEATURE_SCHEMA, NODE_DIM
        else:
            FEATURE_SCHEMA, NODE_DIM = "legacy-11", 11
        st.write(
            "**Active runtime GIN input:** "
            f"{FEATURE_SCHEMA} ({NODE_DIM} node features)."
        )
        gin_data = run_data.get("full_gin_data", {})
        if gin_data and not use_pre:
            st.write(
                "**Legacy GraphExporter representation (12 features; not the active "
                "V5/V6/V7 inference tensor):**"
            )
            st.json(
                {
                    "num_nodes": gin_data.get("num_nodes"),
                    "num_edges": gin_data.get("num_edges"),
                    "node_feature_dim": gin_data.get("node_feature_dim"),
                    "edge_feature_dim": gin_data.get("edge_feature_dim"),
                    "node_mapping": gin_data.get("node_mapping"),
                    "interaction_summary": gin_data.get("interaction_summary"),
                }
            )


def _render_capability_enforcement(run_data: Dict[str, Any]) -> None:
    st.markdown(
        "<div class='tl-section-heading'>5. Capability Enforcement & Revocation Status</div>",
        unsafe_allow_html=True,
    )

    result = run_data["result"]
    revoked_caps = result.get("revoked_capabilities", [])
    revoked_entries = run_data.get("revoked_entries", [])
    enforcement_records = run_data.get("enforcement_records", [])
    worker_b_result = result.get("worker_b_result", {})

    c1, c2, c3 = st.columns(3)
    c1.metric("Workflow Status", result.get("workflow_status", "UNKNOWN"))
    c2.metric("Revoked Capabilities", len(revoked_caps))
    c3.metric("Enforcement / Blocked Events", len(enforcement_records))

    if revoked_entries:
        st.error(
            "Active Session Revocations Recorded by MockTools: "
            + ", ".join(
                f"{e['agent_id']} -> {e['capability']}" for e in revoked_entries
            )
        )
    else:
        st.success("No capabilities were revoked during this session.")

    col_records, col_worker = st.columns([1.4, 1.0])

    with col_records:
        st.subheader("Actual Enforcement & Blocked Telemetry Records")
        if enforcement_records:
            st.dataframe(
                [
                    {
                        "Seq": r["seq"],
                        "Operation": r["operation"],
                        "Agent": r["agent_id"],
                        "Tool": r["tool_id"],
                        "Capability": r["requested_capability"],
                        "Granted": r["granted_capability"],
                        "Outcome": r["outcome"],
                        "Context": r["text_context"],
                    }
                    for r in enforcement_records
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No POLICY_ENFORCEMENT or BLOCKED events recorded in this session.")

    with col_worker:
        st.subheader("Worker Agent B Execution Outcome")
        st.json(worker_b_result)

    st.subheader("Static Capability Policy vs. Session Revocations (config/capabilities.json)")
    revoked_pairs = {(e["agent_id"], e["capability"]) for e in revoked_entries}
    policy_rows: List[Dict[str, Any]] = []
    for agent_id, agent_cfg in run_data.get("policy_agents", {}).items():
        role = agent_cfg.get("role", "-")
        for cap in agent_cfg.get("allowed_capabilities", []):
            is_rev = (agent_id, cap) in revoked_pairs
            policy_rows.append(
                {
                    "Agent": agent_id,
                    "Role": role,
                    "Capability": cap,
                    "Session Status": "REVOKED" if is_rev else "ALLOWED",
                }
            )
    if policy_rows:
        st.dataframe(policy_rows, use_container_width=True, hide_index=True)

    with st.expander("Tool-to-Capability Mapping (AuthorizationManager)"):
        st.json(run_data.get("policy_tool_mapping", {}))


def _render_telemetry_stream(run_data: Dict[str, Any]) -> None:
    st.markdown(
        "<div class='tl-section-heading'>6. Live Telemetry Event Stream</div>",
        unsafe_allow_html=True,
    )

    records = run_data.get("event_records", [])
    if not records:
        st.warning("No telemetry events were recorded for this session.")
        return

    ops = sorted({r["operation"] for r in records})
    outcomes = sorted({r["outcome"] for r in records})

    f1, f2 = st.columns(2)
    selected_ops = f1.multiselect(
        "Filter by Operation",
        options=ops,
        default=ops,
    )
    selected_outcomes = f2.multiselect(
        "Filter by Outcome",
        options=outcomes,
        default=outcomes,
    )

    filtered = [
        r
        for r in records
        if r["operation"] in selected_ops and r["outcome"] in selected_outcomes
    ]

    st.dataframe(
        [
            {
                "#": r["seq"],
                "Timestamp (UTC)": r["timestamp"],
                "Agent": r["agent_id"],
                "Parent": r["parent_agent"],
                "Operation": r["operation"],
                "Tool": r["tool_id"],
                "Capability": r["requested_capability"],
                "Granted": r["granted_capability"],
                "Outcome": r["outcome"],
                "Context": r["text_context"],
            }
            for r in filtered
        ],
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Raw Telemetry JSON (TelemetryLogger.export_json)"):
        st.code(run_data.get("events_json", "[]"), language="json")


def main() -> None:
    _inject_styles()

    if "run_data" not in st.session_state:
        st.session_state["run_data"] = None

    backend_status = inspect_backend_status(PROJECT_ROOT)

    # Sidebar: Scenario Controls & Navigation
    with st.sidebar:
        st.markdown("## 🛡️ TrustLock Controls")
        st.caption("Zero-Trust M2M Agent Telemetry Demo")

        scenario_options = list(SCENARIO_DEFINITIONS.keys())
        selected_scenario = st.selectbox(
            "Select Scenario",
            options=scenario_options,
            format_func=lambda key: SCENARIO_DEFINITIONS[key]["short_label"],
        )
        st.caption(SCENARIO_DEFINITIONS[selected_scenario]["description"])

        variation_index = st.number_input(
            "Variation Index",
            min_value=0,
            max_value=99,
            value=0,
            step=1,
            help="Selects deterministic prompt/query variation in WorkerAgentA & WorkerAgentB.",
        )

        default_sid = SCENARIO_DEFINITIONS[selected_scenario]["default_session_id"]
        custom_session_id = st.text_input(
            "Session ID (optional)",
            value="",
            placeholder=default_sid,
            help=f"Leave blank to use default '{default_sid}'.",
        )

        run_clicked = st.button(
            "▶ Run Selected Scenario",
            type="primary",
            use_container_width=True,
        )

        if st.button("Clear Current Results", use_container_width=True):
            st.session_state["run_data"] = None

        st.divider()
        layout_mode = st.radio(
            "Dashboard Navigation",
            options=["Section Tabs (Recommended)", "All Sections Vertically"],
            index=0,
        )

    if run_clicked:
        with st.spinner(f"Executing {selected_scenario} (variation {variation_index})..."):
            st.session_state["run_data"] = execute_scenario(
                scenario_type=selected_scenario,
                variation_index=int(variation_index),
                session_id=None if custom_session_id == "" else custom_session_id,
            )

    # Top Header Banner
    st.markdown(
        """
        <div class='tl-header'>
            <p class='tl-title'>🛡️ TrustLock — Zero-Trust Real-Time Telemetry Framework</p>
            <p class='tl-subtitle'>
                Machine-to-Machine Agent Orchestration • Dynamic Interaction Graphs •
                Neuro-Symbolic Risk Engine • Capability Attenuation
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    run_data = st.session_state.get("run_data")

    # Quick-run buttons when no scenario has been executed yet
    if run_data is None:
        _render_system_overview(backend_status, None)
        st.info(
            "Select a scenario in the sidebar or click one of the quick-launch buttons "
            "below to run the live TrustLock backend."
        )
        q1, q2, q3 = st.columns(3)
        if q1.button("▶ Run Scenario A (NORMAL)", use_container_width=True):
            st.session_state["run_data"] = execute_scenario("NORMAL", 0)
            st.rerun()
        if q2.button("▶ Run Scenario B (BENIGN_DRIFT)", use_container_width=True):
            st.session_state["run_data"] = execute_scenario("BENIGN_DRIFT", 0)
            st.rerun()
        if q3.button("▶ Run Scenario C (SUSPICIOUS_EXPLOITATION)", use_container_width=True):
            st.session_state["run_data"] = execute_scenario("SUSPICIOUS_EXPLOITATION", 0)
            st.rerun()
        return

    if not run_data.get("ok"):
        _render_system_overview(backend_status, None)
        st.error(run_data.get("error", "Unknown backend execution error."))
        return

    if layout_mode == "All Sections Vertically":
        _render_system_overview(backend_status, run_data)
        _render_risk_classification(run_data)
        _render_model_predictions(run_data)
        _render_interaction_graph(run_data)
        _render_capability_enforcement(run_data)
        _render_telemetry_stream(run_data)
    else:
        tab_overview, tab_models, tab_graph, tab_enforce, tab_stream = st.tabs(
            [
                "Overview & Risk",
                "Semantic & GIN Predictions",
                "Agent Interaction Graph",
                "Capability Enforcement",
                "Telemetry Event Stream",
            ]
        )
        with tab_overview:
            _render_system_overview(backend_status, run_data)
            _render_risk_classification(run_data)
        with tab_models:
            _render_model_predictions(run_data)
        with tab_graph:
            _render_interaction_graph(run_data)
        with tab_enforce:
            _render_capability_enforcement(run_data)
        with tab_stream:
            _render_telemetry_stream(run_data)


if __name__ == "__main__":
    main()
