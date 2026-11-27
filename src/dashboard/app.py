"""Live Streamlit Dashboard for Uncertainty-Aware Online Learning under Concept Drift."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repository root is on sys.path when invoked via `streamlit run src/dashboard/app.py`
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    TOPIC_DRIFT_EVENTS,
    TOPIC_LOW_CONFIDENCE_ALERTS,
    PipelineConfig,
)
from src.datasets import DATASET_REGISTRY
from src.engine.prequential_worker import PrequentialEngine
from src.evaluation.metrics import (
    compute_risk_coverage_curve,
    records_to_dataframe,
    summarize_run,
)

st.set_page_config(
    page_title="Uncertainty-Aware Online Learning — Stream Processing Lab",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Uncertainty-Aware Online Learning under Concept Drift")
st.caption(
    "7th-Semester Stream Processing Lab · True O(1) Incremental Ensembles (River) · "
    "Adaptive Conformal Inference (ACI) · ADWIN Drift Detection · Selective Abstention Routing"
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Stream & UQ Configuration")

    dataset_labels = {
        "synthetic_regression_drift": "Synthetic Regression (Abrupt + Gradual + Volatility Drift)",
        "bike_sharing_demand": "Bike Sharing Demand (Weather & Holiday Shocks)",
        "synthetic_classification_sea": "Synthetic Classification (SEA Concept Drift)",
        "elec2_price_shift": "Electricity Market (Elec2 Price Shift)",
    }
    dataset_name = st.selectbox(
        "Dataset Stream",
        options=list(dataset_labels.keys()),
        format_func=lambda k: dataset_labels[k],
    )
    task_type = DATASET_REGISTRY[dataset_name][0]

    n_samples = st.slider("Stream Length (events)", min_value=600, max_value=4000, value=1800, step=200)
    target_cov = st.slider("Target Coverage (1 - α)", min_value=0.80, max_value=0.98, value=0.90, step=0.01)
    alpha_target = round(1.0 - target_cov, 4)
    gamma = st.slider("ACI Learning Rate (γ)", min_value=0.005, max_value=0.060, value=0.020, step=0.005)
    delay_steps = st.slider("Delayed Ground-Truth Lag (D steps)", min_value=0, max_value=150, value=0, step=10)
    max_abstain = st.slider("Target Abstention Rate (Selective Prediction)", min_value=0.05, max_value=0.35, value=0.15, step=0.05)
    enable_drift = st.checkbox("Enable ADWIN Drift Detector + γ-Boost", value=True)
    n_members = st.slider("Online Ensemble Size (M)", min_value=3, max_value=11, value=7, step=2)

    run_clicked = st.button("▶ Run Streaming Simulation", type="primary", use_container_width=True)


@st.cache_data(show_spinner=False)
def execute_comparison_run(
    dataset_name: str,
    task_type: str,
    n_samples: int,
    alpha_target: float,
    gamma: float,
    delay_steps: int,
    max_abstain: float,
    enable_drift: bool,
    n_members: int,
):
    # 1. Uncertainty-Aware ACI + ADWIN pipeline
    cfg_aci = PipelineConfig(
        task_type=task_type,
        dataset_name=dataset_name,
        n_samples=n_samples,
        alpha_target=alpha_target,
        gamma=gamma,
        label_delay_steps=delay_steps,
        max_abstention_rate=max_abstain,
        enable_drift_detector=enable_drift,
        n_ensemble_members=n_members,
        static_conformal=False,
    )
    engine_aci = PrequentialEngine(cfg_aci)
    records_aci = engine_aci.run_dataset()
    df_aci = records_to_dataframe(records_aci)
    summary_aci = summarize_run(records_aci, alpha_target=alpha_target)
    rc_aci = compute_risk_coverage_curve(records_aci)
    alerts = engine_aci.broker.read_all(TOPIC_LOW_CONFIDENCE_ALERTS)
    drifts = engine_aci.broker.read_all(TOPIC_DRIFT_EVENTS)

    # 2. Naive Static Conformal Baseline (fixed alpha_t = alpha_target, no drift boost)
    cfg_static = PipelineConfig(
        task_type=task_type,
        dataset_name=dataset_name,
        n_samples=n_samples,
        alpha_target=alpha_target,
        gamma=0.0,
        label_delay_steps=delay_steps,
        max_abstention_rate=max_abstain,
        enable_drift_detector=False,
        n_ensemble_members=n_members,
        static_conformal=True,
    )
    engine_static = PrequentialEngine(cfg_static)
    records_static = engine_static.run_dataset()
    df_static = records_to_dataframe(records_static)
    summary_static = summarize_run(records_static, alpha_target=alpha_target)

    return df_aci, summary_aci, rc_aci, alerts, drifts, df_static, summary_static


if "has_run" not in st.session_state or run_clicked:
    st.session_state["has_run"] = True

with st.spinner("Streaming events through prequential online ensemble & ACI engine..."):
    df_aci, summary_aci, rc_aci, alerts, drifts, df_static, summary_static = execute_comparison_run(
        dataset_name=dataset_name,
        task_type=task_type,
        n_samples=n_samples,
        alpha_target=alpha_target,
        gamma=gamma,
        delay_steps=delay_steps,
        max_abstain=max_abstain,
        enable_drift=enable_drift,
        n_members=n_members,
    )

# ---------------------------------------------------------------------------
# Top KPI Strip
# ---------------------------------------------------------------------------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "ACI Empirical Coverage",
    f"{summary_aci['empirical_coverage'] * 100:.1f}%",
    delta=f"{(summary_aci['empirical_coverage'] - target_cov) * 100:+.1f}% vs {target_cov*100:.0f}% target",
)
k2.metric(
    "Static Baseline Coverage",
    f"{summary_static['empirical_coverage'] * 100:.1f}%",
    delta=f"{(summary_static['empirical_coverage'] - target_cov) * 100:+.1f}% vs target",
)
k3.metric(
    "Error Drop @ 15% Abstain",
    f"{summary_aci['rc_error_reduction_at_15pct']:.1f}%",
    delta=f"{len(alerts)} alerts routed",
)
k4.metric(
    "ADWIN Drift Alerts",
    f"{summary_aci['drift_alerts_fired']}",
    delta=f"Delay D = {delay_steps}",
)
k5.metric(
    "P99 Event Latency",
    f"{summary_aci['p99_latency_ms']:.2f} ms",
    delta=f"{summary_aci['throughput_eps']:.0f} ev/sec",
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Live Stream & Confidence Bands",
        "2. Coverage & Dynamic α_t Adaptation",
        "3. Selective Abstention & Alerts Topic",
        "4. SLA Telemetry & Lab Export",
    ]
)

with tab1:
    st.subheader("Real-Time Predictions, Adaptive Conformal Bounds & Drift Markers")
    win_start, win_end = st.slider(
        "Inspect Event Window",
        min_value=1,
        max_value=int(df_aci["event_id"].max()),
        value=(1, min(int(df_aci["event_id"].max()), 1200)),
    )
    view_df = df_aci[(df_aci["event_id"] >= win_start) & (df_aci["event_id"] <= win_end)]

    fig = go.Figure()
    if task_type == "regression":
        fig.add_trace(
            go.Scatter(
                x=view_df["event_id"],
                y=view_df["upper_bound"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=view_df["event_id"],
                y=view_df["lower_bound"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(59, 130, 246, 0.22)",
                name=f"ACI {target_cov*100:.0f}% Prediction Interval",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=view_df["event_id"],
                y=view_df["y_true"],
                mode="markers",
                marker=dict(size=3.5, color="#1f2937", opacity=0.65),
                name="True Stream Value (y_t)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=view_df["event_id"],
                y=view_df["y_hat"],
                mode="lines",
                line=dict(color="#2563eb", width=1.8),
                name="Online Ensemble Mean (ŷ_t)",
            )
        )
        abstained_pts = view_df[view_df["abstained"]]
        if not abstained_pts.empty:
            fig.add_trace(
                go.Scatter(
                    x=abstained_pts["event_id"],
                    y=abstained_pts["y_hat"],
                    mode="markers",
                    marker=dict(size=6, color="#f59e0b", symbol="diamond"),
                    name="Abstained -> low-confidence-alerts",
                )
            )
        fig.update_yaxes(title_text="Target Value / Prediction Band")
    else:
        rolling_acc = (1.0 - view_df["error"]).rolling(60, min_periods=10).mean()
        rolling_set = view_df["interval_width"].rolling(60, min_periods=10).mean()
        fig.add_trace(
            go.Scatter(
                x=view_df["event_id"],
                y=rolling_acc,
                mode="lines",
                line=dict(color="#2563eb", width=2.0),
                name="Rolling Accuracy (60-event window)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=view_df["event_id"],
                y=view_df["epistemic_uncertainty"].rolling(40, min_periods=5).mean(),
                mode="lines",
                line=dict(color="#f59e0b", width=1.8),
                name="Rolling Predictive Entropy H(p_t)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=view_df["event_id"],
                y=rolling_set / 2.0,
                mode="lines",
                line=dict(color="#10b981", width=1.6, dash="dot"),
                name="Avg Conformal Set Size / 2",
            )
        )
        fig.update_yaxes(title_text="Accuracy / Entropy / Normalized Set Size")

    for ev_id in view_df.loc[view_df["is_injected_drift"], "event_id"]:
        fig.add_vline(x=int(ev_id), line_width=2, line_dash="dash", line_color="#dc2626", annotation_text="Injected Drift")

    for ev_id in view_df.loc[view_df["drift_detected"], "event_id"].iloc[:12]:
        fig.add_vline(x=int(ev_id), line_width=1, line_dash="dot", line_color="#9333ea")

    fig.update_layout(
        height=440,
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis_title="Stream Event ID (t)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Empirical Coverage Guarantee & Dynamic α_t Trajectory")
    c1, c2 = st.columns(2)

    roll_aci = df_aci["covered"].astype(float).rolling(150, min_periods=20).mean()
    roll_static = df_static["covered"].astype(float).rolling(150, min_periods=20).mean()

    fig_cov = go.Figure()
    fig_cov.add_trace(go.Scatter(x=df_aci["event_id"], y=roll_aci, name="ACI + ADWIN Coverage", line=dict(color="#2563eb", width=2.2)))
    fig_cov.add_trace(go.Scatter(x=df_static["event_id"], y=roll_static, name="Static Conformal Baseline", line=dict(color="#9ca3af", width=1.8, dash="dash")))
    fig_cov.add_hline(y=target_cov, line_dash="dot", line_color="#16a34a", annotation_text=f"Target {target_cov:.2f}")
    for ev_id in df_aci.loc[df_aci["is_injected_drift"], "event_id"]:
        fig_cov.add_vline(x=int(ev_id), line_width=1.5, line_dash="dash", line_color="#dc2626")
    fig_cov.update_layout(
        title="Rolling 150-Event Empirical Coverage",
        xaxis_title="Event ID (t)",
        yaxis_title="Coverage",
        yaxis_range=[0.4, 1.02],
        height=380,
    )
    c1.plotly_chart(fig_cov, use_container_width=True)

    fig_alpha = go.Figure()
    fig_alpha.add_trace(go.Scatter(x=df_aci["event_id"], y=df_aci["alpha_t"], name="Dynamic α_t (ACI)", line=dict(color="#7c3aed", width=2.0)))
    fig_alpha.add_hline(y=alpha_target, line_dash="dot", line_color="#6b7280", annotation_text=f"Nominal α={alpha_target:.2f}")
    fig_alpha.add_trace(
        go.Scatter(
            x=df_aci["event_id"],
            y=df_aci["interval_width"].rolling(60, min_periods=10).mean(),
            name="Rolling Interval Width / Set Size",
            yaxis="y2",
            line=dict(color="#ea580c", width=1.6),
        )
    )
    fig_alpha.update_layout(
        title="Dynamic α_t Adaptation vs. Interval Width (Sharpness)",
        xaxis_title="Event ID (t)",
        yaxis=dict(title="Miscoverage Rate α_t"),
        yaxis2=dict(title="Avg Width / Set Size", overlaying="y", side="right"),
        height=380,
    )
    c2.plotly_chart(fig_alpha, use_container_width=True)

with tab3:
    st.subheader("Selective Prediction (Risk-Coverage Curve) & Low-Confidence Alerts Sink")
    col_rc, col_tbl = st.columns([1.1, 1.0])

    fig_rc = go.Figure()
    fig_rc.add_trace(
        go.Scatter(
            x=rc_aci["abstention_rate"] * 100.0,
            y=rc_aci["risk"],
            mode="lines+markers",
            line=dict(color="#0ea5e9", width=2.5),
            marker=dict(size=8),
            name="Selective Prediction Risk",
        )
    )
    fig_rc.update_layout(
        title="Risk-Coverage Curve (Lower Risk as Most Uncertain Events Are Rejected)",
        xaxis_title="Abstention Rate (% of Stream Routed to Human-in-the-Loop)",
        yaxis_title="Mean Absolute Error / Classification Error Rate",
        height=380,
    )
    col_rc.plotly_chart(fig_rc, use_container_width=True)

    col_tbl.markdown(f"**Latest Events on Topic `{TOPIC_LOW_CONFIDENCE_ALERTS}` ({len(alerts)} total)**")
    if alerts:
        alerts_df = pd.DataFrame(alerts[-25:])[
            ["event_id", "y_hat", "uncertainty_score", "threshold_tau", "alpha_t", "reason"]
        ]
        col_tbl.dataframe(alerts_df, use_container_width=True, height=340)
    else:
        col_tbl.info("No events exceeded the abstention threshold τ in this run.")

with tab4:
    st.subheader("Real-Time Streaming SLA Telemetry & Lab Report Export")
    t1, t2 = st.columns(2)

    fig_lat = go.Figure()
    fig_lat.add_trace(go.Histogram(x=df_aci["latency_ms"], nbinsx=45, marker_color="#3b82f6", name="Event Latency"))
    fig_lat.add_vline(x=5.0, line_dash="dash", line_color="#dc2626", annotation_text="5 ms SLA Budget")
    fig_lat.update_layout(
        title="Per-Event Processing Latency Distribution (ms)",
        xaxis_title="Latency (ms)",
        yaxis_title="Event Count",
        height=350,
    )
    t1.plotly_chart(fig_lat, use_container_width=True)

    comp_df = pd.DataFrame(
        [
            {"Method": "ACI + ADWIN (Proposed)", **summary_aci},
            {"Method": "Static Conformal (Baseline)", **summary_static},
        ]
    )
    t2.markdown("**Quantitative Comparison Table (Ready for Lab Report)**")
    t2.dataframe(
        comp_df[
            [
                "Method",
                "empirical_coverage",
                "post_drift_coverage",
                "avg_interval_width",
                "mean_error",
                "accepted_error",
                "p99_latency_ms",
            ]
        ],
        use_container_width=True,
    )
    t2.download_button(
        label="⬇ Download Full Stream Predictions (CSV)",
        data=df_aci.to_csv(index=False).encode("utf-8"),
        file_name=f"uq_online_{dataset_name}.csv",
        mime="text/csv",
    )
