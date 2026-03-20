import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils import model_registry
from datetime import datetime

st.set_page_config(
    page_title="Model Management - WMS",
    page_icon="🗂️",
    layout="wide"
)

from utils.auth import require_login, require_role, audit
if not require_login(): st.stop()
if not require_role(["analyst", "admin"]): st.stop()

st.title("🗂️ Model Management")
st.markdown("Xem, so sánh và quản lý các phiên bản mô hình ML đã lưu.")

from utils.onboarding import show_progress_bar
show_progress_bar()

# ── Registry overview ─────────────────────────────────────────────────────────
models = model_registry.list_models()

if not models:
    with st.container(border=True):
        c1, c2, c3 = st.columns([0.07, 0.73, 0.20])
        with c1:
            st.markdown("## 🤖")
        with c2:
            st.markdown("**Chưa có model nào được lưu.**")
            st.caption("Huấn luyện mô hình đầu tiên trên trang ML Forecasting, sau đó quay lại đây để quản lý.")
        with c3:
            st.page_link("pages/03_ML_Forecasting.py", label="Đi tới →")
    st.stop()

active_version = model_registry.get_active_version()

# Summary KPIs
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Versions", len(models))
with col2:
    best = max(models, key=lambda m: m["metrics"].get("test_r2", -1))
    st.metric("Best R² (all time)", f"{best['metrics'].get('test_r2', 0):.4f}", help=f"Version: {best['version']}")
with col3:
    latest = models[0]
    st.metric("Latest Version", f"#{latest['version_num']}")
with col4:
    st.metric("Active Version", f"#{next((m['version_num'] for m in models if m['version'] == active_version), '—')}")

st.markdown("---")

# ── Model History Table ───────────────────────────────────────────────────────
st.header("📋 Model Version History")

history_df = model_registry.get_metrics_history()

if not history_df.empty:
    # Highlight active row
    def highlight_active(row):
        if row["Is Active"]:
            return ["background-color: #d4edda"] * len(row)
        return [""] * len(row)

    display_cols = ["Version #", "Model Type", "Trained At", "Test R²", "Test MAE",
                    "Test RMSE", "CV Score", "Training Rows", "Data Range", "Notes", "Is Active"]
    display_df = history_df[display_cols].copy()
    display_df["Is Active"] = display_df["Is Active"].map({True: "✅ Active", False: ""})
    display_df["Trained At"] = pd.to_datetime(display_df["Trained At"]).dt.strftime("%Y-%m-%d %H:%M")

    st.dataframe(
        display_df.style.apply(highlight_active, axis=1),
        use_container_width=True,
        hide_index=True
    )

st.markdown("---")

# ── Load / Activate a Version ─────────────────────────────────────────────────
st.header("🔄 Load a Model Version")

version_options = {f"v{m['version_num']} — {m['model_type']} ({m['trained_at'][:10]}) | R²={m['metrics'].get('test_r2', 0):.4f}": m['version']
                  for m in models}

selected_label = st.selectbox("Select version to load", list(version_options.keys()))
selected_version = version_options[selected_label]

col1, col2 = st.columns(2)

with col1:
    if st.button("📥 Load this version into session", type="primary"):
        try:
            payload = model_registry.load_model(selected_version)
            st.session_state.ml_model = payload["model"]
            st.session_state.scaler = payload["scaler"]
            st.session_state.feature_names = payload["feature_names"]
            st.session_state.model_metrics = payload["metadata"].get("metrics", {})
            st.session_state.active_model_version = selected_version
            model_registry.set_active_version(selected_version)
            st.success(f"✅ Loaded **{selected_version}** and set as active model.")
            st.rerun()
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")

with col2:
    if st.button("🗑️ Delete this version", type="secondary"):
        if selected_version == active_version:
            st.warning("Cannot delete the currently active model. Please activate another version first.")
        else:
            try:
                model_registry.delete_model(selected_version)
                st.success(f"Deleted version **{selected_version}**.")
                st.rerun()
            except Exception as e:
                st.error(f"Error deleting: {str(e)}")

st.markdown("---")

# ── Model Comparison ──────────────────────────────────────────────────────────
st.header("⚖️ Compare Two Versions")

if len(models) < 2:
    st.info("You need at least 2 saved versions to compare.")
else:
    col1, col2 = st.columns(2)

    version_map = {f"v{m['version_num']} — {m['model_type']} ({m['trained_at'][:10]})": m['version']
                   for m in models}
    labels = list(version_map.keys())

    with col1:
        v1_label = st.selectbox("Version A (baseline)", labels, index=1, key="cmp_v1")
    with col2:
        v2_label = st.selectbox("Version B (new)", labels, index=0, key="cmp_v2")

    v1 = version_map[v1_label]
    v2 = version_map[v2_label]

    if v1 == v2:
        st.warning("Please select two different versions.")
    else:
        try:
            comparison = model_registry.compare_two_versions(v1, v2)

            metric_labels = {
                "test_r2": "Test R²",
                "test_mae": "Test MAE ($)",
                "test_rmse": "Test RMSE ($)",
                "cv_mean": "CV Score (mean)",
                "train_r2": "Train R²",
            }
            higher_is_better = {"test_r2", "cv_mean", "train_r2"}

            rows = []
            for key, label in metric_labels.items():
                data = comparison[key]
                delta = data["delta"]
                if key in higher_is_better:
                    improved = delta > 0
                else:
                    improved = delta < 0
                arrow = "⬆️ Improved" if improved else ("⬇️ Worse" if delta != 0 else "No change")
                rows.append({
                    "Metric": label,
                    "Version A": round(data["v1"], 4),
                    "Version B": round(data["v2"], 4),
                    "Delta (B − A)": round(delta, 4),
                    "Assessment": arrow,
                })

            cmp_df = pd.DataFrame(rows)
            st.dataframe(cmp_df, use_container_width=True, hide_index=True)

            # Radar / bar chart comparison
            fig = go.Figure()
            metrics_for_chart = ["Test R²", "CV Score (mean)", "Train R²"]
            chart_keys = ["test_r2", "cv_mean", "train_r2"]

            v1_vals = [comparison[k]["v1"] for k in chart_keys]
            v2_vals = [comparison[k]["v2"] for k in chart_keys]

            fig.add_trace(go.Bar(name=f"Version A ({v1_label[:10]})", x=metrics_for_chart, y=v1_vals,
                                 marker_color='steelblue'))
            fig.add_trace(go.Bar(name=f"Version B ({v2_label[:10]})", x=metrics_for_chart, y=v2_vals,
                                 marker_color='darkorange'))
            fig.update_layout(
                title="Model Performance Comparison (R² & CV)",
                barmode='group',
                yaxis_title="Score",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"Comparison error: {str(e)}")

st.markdown("---")

# ── Performance Trend Chart ───────────────────────────────────────────────────
st.header("📈 Performance Trend Across Versions")

if len(models) >= 2:
    trend_df = model_registry.get_metrics_history()
    trend_df = trend_df.sort_values("Version #")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=trend_df["Version #"], y=trend_df["Test R²"],
        mode='lines+markers', name='Test R²',
        line=dict(color='steelblue', width=2),
        marker=dict(size=8)
    ))
    fig.add_trace(go.Scatter(
        x=trend_df["Version #"], y=trend_df["CV Score"],
        mode='lines+markers', name='CV Score',
        line=dict(color='darkorange', width=2, dash='dot'),
        marker=dict(size=8)
    ))
    fig.update_layout(
        title="Model Accuracy Over Training Iterations",
        xaxis_title="Version #",
        yaxis_title="Score",
        height=400,
        xaxis=dict(tickmode='linear', dtick=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    # MAE Trend
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=trend_df["Version #"], y=trend_df["Test MAE"],
        mode='lines+markers', name='Test MAE',
        line=dict(color='crimson', width=2),
        marker=dict(size=8)
    ))
    fig2.update_layout(
        title="Error Reduction Over Training Iterations (lower is better)",
        xaxis_title="Version #",
        yaxis_title="MAE ($)",
        height=350,
        xaxis=dict(tickmode='linear', dtick=1),
    )
    st.plotly_chart(fig2, use_container_width=True)

else:
    st.info("Train more model versions to see performance trends.")

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.subheader("Registry Summary")
st.sidebar.write(f"**Total saved models:** {len(models)}")
st.sidebar.write(f"**Active version:** {active_version or 'None'}")
if st.session_state.get("active_model_version"):
    st.sidebar.success(f"✅ Session model: {st.session_state.active_model_version}")
else:
    st.sidebar.warning("⚠️ No model loaded in session")
