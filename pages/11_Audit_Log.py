import streamlit as st
import pandas as pd
from datetime import datetime
from utils.auth import require_login, require_role, load_audit_log

st.set_page_config(page_title="Audit Log - WMS", page_icon="🗒️", layout="wide")
if not require_login(): st.stop()
if not require_role(["admin"]): st.stop()

st.title("🗒️ Audit Log — Lịch sử thao tác")
st.markdown("Toàn bộ hành động được ghi lại theo thời gian thực để phục vụ kiểm tra và bảo mật.")

logs = load_audit_log()

if not logs:
    st.info("Chưa có log nào. Các hành động sẽ được ghi lại khi người dùng thao tác trong hệ thống.")
    st.stop()

df = pd.DataFrame(reversed(logs))  # newest first
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["Thời gian"]     = df["timestamp"].dt.strftime("%d/%m/%Y %H:%M:%S")
df["Người dùng"]    = df["username"]
df["Vai trò"]       = df["role"]
df["Hành động"]     = df["action"]
df["Chi tiết"]      = df["detail"]

# ── KPIs ──────────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("Tổng log", len(df))
c2.metric("Người dùng hoạt động", df["Người dùng"].nunique())
c3.metric("Loại hành động", df["Hành động"].nunique())
c4.metric("Log hôm nay",
          (df["timestamp"].dt.date == datetime.now().date()).sum())

st.markdown("---")

# ── Filters ───────────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)
with col1:
    users = ["— Tất cả —"] + sorted(df["Người dùng"].unique().tolist())
    sel_user = st.selectbox("Lọc theo người dùng", users)
with col2:
    actions = ["— Tất cả —"] + sorted(df["Hành động"].unique().tolist())
    sel_action = st.selectbox("Lọc theo hành động", actions)
with col3:
    date_from = st.date_input("Từ ngày", value=df["timestamp"].min().date())
    date_to   = st.date_input("Đến ngày", value=datetime.now().date())

filtered = df.copy()
if sel_user != "— Tất cả —":
    filtered = filtered[filtered["Người dùng"] == sel_user]
if sel_action != "— Tất cả —":
    filtered = filtered[filtered["Hành động"] == sel_action]
filtered = filtered[
    (filtered["timestamp"].dt.date >= date_from) &
    (filtered["timestamp"].dt.date <= date_to)
]

st.caption(f"Hiển thị {len(filtered):,} / {len(df):,} bản ghi")

# ── Table ─────────────────────────────────────────────────────────────────────
show_cols = ["Thời gian", "Người dùng", "Vai trò", "Hành động", "Chi tiết"]
st.dataframe(filtered[show_cols], use_container_width=True, hide_index=True)

# ── Action frequency chart ────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📊 Thống kê hành động")

import plotly.express as px
col1, col2 = st.columns(2)

with col1:
    action_counts = filtered["Hành động"].value_counts().reset_index()
    action_counts.columns = ["Hành động", "Số lần"]
    fig = px.bar(action_counts, x="Số lần", y="Hành động", orientation="h",
                 title="Tần suất theo loại hành động",
                 color="Số lần", color_continuous_scale="Blues")
    fig.update_layout(height=350, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    user_counts = filtered["Người dùng"].value_counts().reset_index()
    user_counts.columns = ["Người dùng", "Số lần"]
    fig2 = px.pie(user_counts, names="Người dùng", values="Số lần",
                  title="Phân bố hoạt động theo người dùng", hole=0.35)
    fig2.update_layout(height=350)
    st.plotly_chart(fig2, use_container_width=True)

# ── Export ────────────────────────────────────────────────────────────────────
csv = filtered[show_cols].to_csv(index=False).encode("utf-8")
st.download_button("📥 Xuất log (.csv)", data=csv,
                   file_name=f"audit_log_{datetime.now().strftime('%Y%m%d')}.csv",
                   mime="text/csv")
