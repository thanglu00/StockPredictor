import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from utils.auth import require_login, is_authenticated, current_user, logout, has_role, ROLES, audit
from utils.onboarding import show_progress_bar
from utils import model_registry

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="WMS - Warehouse Management System",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Session state defaults ─────────────────────────────────────────────────────
_defaults = {
    "sales_data": None, "product_metadata": None, "ml_model": None,
    "forecasts": None, "processed_ml_data": None, "label_encoders": None,
    "scaler": None, "feature_names": None, "model_metrics": None,
    "predictions": None, "active_model_version": None,
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Auth wall ──────────────────────────────────────────────────────────────────
if not require_login():
    st.stop()

user = current_user()
role = user.get("role", "viewer")

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"### 📦 WMS")
    st.caption(f"Xin chào, **{user.get('name', user.get('username'))}**  \n{ROLES.get(role, {}).get('label', role)}")

    if st.button("🚪 Đăng xuất", use_container_width=True):
        logout()
        st.rerun()

    st.markdown("---")
    st.markdown("**Điều hướng**")

    st.page_link("app.py",                              label="🏠 Tổng quan")
    st.page_link("pages/01_Data_Upload.py",             label="📁 Tải dữ liệu")
    st.page_link("pages/02_Inventory_Dashboard.py",     label="📊 Dashboard")
    st.page_link("pages/03_ML_Forecasting.py",          label="🤖 ML Forecasting")
    st.page_link("pages/04_Demand_Predictions.py",      label="🔮 Demand Predictions")
    st.page_link("pages/06_SKU_Daily_Forecast.py",      label="📅 SKU Daily Forecast")
    st.page_link("pages/08_Inventory_Recommendations.py", label="📦 Khuyến nghị tồn kho")
    st.page_link("pages/09_WhatIf_Simulation.py",       label="🔬 Mô phỏng What-If")
    st.page_link("pages/05_Model_Management.py",        label="🗂️ Model Management")
    st.page_link("pages/10_Reports.py",                 label="📄 Báo cáo")

    if role == "admin":
        st.markdown("---")
        st.markdown("**Quản trị**")
        st.page_link("pages/07_User_Management.py",    label="👥 Quản lý người dùng")
        st.page_link("pages/11_Audit_Log.py",          label="🗒️ Audit Log")

    show_progress_bar()

# ── Main content ───────────────────────────────────────────────────────────────
st.title("🏢 Warehouse Management System")
st.markdown("Hệ thống quản lý kho tích hợp dự báo nhu cầu bằng Machine Learning.")

# ── Role-based quick access ────────────────────────────────────────────────────
ROLE_QUICK = {
    "admin":   [("📊 Dashboard", "pages/02_Inventory_Dashboard.py"),
                ("👥 Users", "pages/07_User_Management.py"),
                ("🗒️ Audit Log", "pages/11_Audit_Log.py"),
                ("📄 Báo cáo", "pages/10_Reports.py")],
    "analyst": [("📁 Tải dữ liệu", "pages/01_Data_Upload.py"),
                ("🤖 ML Forecasting", "pages/03_ML_Forecasting.py"),
                ("🗂️ Model Management", "pages/05_Model_Management.py"),
                ("📄 Báo cáo", "pages/10_Reports.py")],
    "manager": [("📊 Dashboard", "pages/02_Inventory_Dashboard.py"),
                ("📅 SKU Forecast", "pages/06_SKU_Daily_Forecast.py"),
                ("📦 Khuyến nghị", "pages/08_Inventory_Recommendations.py"),
                ("🔬 What-If", "pages/09_WhatIf_Simulation.py")],
    "viewer":  [("📊 Dashboard", "pages/02_Inventory_Dashboard.py"),
                ("🔮 Dự đoán", "pages/04_Demand_Predictions.py"),
                ("📅 SKU Forecast", "pages/06_SKU_Daily_Forecast.py"),
                ("📄 Báo cáo", "pages/10_Reports.py")],
}

quick_links = ROLE_QUICK.get(role, ROLE_QUICK["viewer"])
st.subheader(f"Truy cập nhanh — {ROLES.get(role, {}).get('label', role)}")
cols = st.columns(len(quick_links))
for col, (label, page) in zip(cols, quick_links):
    with col:
        with st.container(border=True):
            st.page_link(page, label=label)

st.markdown("---")

# ── System KPIs ────────────────────────────────────────────────────────────────
models = model_registry.list_models()
c1, c2, c3, c4, c5 = st.columns(5)

has_data = st.session_state.sales_data is not None
sales_df = st.session_state.sales_data

c1.metric("Dữ liệu", "✅ Sẵn sàng" if has_data else "❌ Chưa tải")
n_sku = sales_df["Product"].nunique() if has_data and "Product" in sales_df.columns else 0
c2.metric("Số SKU", f"{n_sku:,}")
total_sales = sales_df["Total Sales"].sum() if has_data and "Total Sales" in sales_df.columns else 0
c3.metric("Doanh số lịch sử", f"${total_sales:,.0f}")
c4.metric("Model đã lưu", len(models))
active_ver = model_registry.get_active_version()
c5.metric("Model active", active_ver.split("_")[0] if active_ver else "—")

st.markdown("---")

# ── Charts (only when data available) ─────────────────────────────────────────
if has_data:
    col1, col2 = st.columns(2)

    with col1:
        if "Invoice Date" in sales_df.columns:
            try:
                by_date = sales_df.groupby("Invoice Date")["Total Sales"].sum().reset_index()
                fig = px.line(by_date, x="Invoice Date", y="Total Sales",
                              title="Xu hướng doanh số",
                              labels={"Total Sales": "Doanh số ($)"})
                fig.update_layout(height=360)
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                pass

    with col2:
        if "Product" in sales_df.columns:
            try:
                top = (sales_df.groupby("Product")["Total Sales"]
                       .sum().sort_values(ascending=False).head(10))
                fig = px.bar(x=top.values, y=top.index, orientation="h",
                             title="Top 10 SKU theo doanh số",
                             labels={"x": "Doanh số ($)", "y": "SKU"},
                             color=top.values, color_continuous_scale="Blues")
                fig.update_layout(height=360, coloraxis_showscale=False)
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                pass

    # Category breakdown
    cat_col = next((c for c in ["Product Category", "Category", "Retailer"]
                    if c in sales_df.columns), None)
    if cat_col and "Total Sales" in sales_df.columns:
        col3, col4 = st.columns(2)
        with col3:
            cat_data = sales_df.groupby(cat_col)["Total Sales"].sum().reset_index()
            fig3 = px.pie(cat_data, names=cat_col, values="Total Sales",
                          title="Doanh số theo danh mục", hole=0.35)
            fig3.update_layout(height=360)
            st.plotly_chart(fig3, use_container_width=True)
        with col4:
            if st.session_state.forecasts is not None:
                fc = st.session_state.forecasts.copy()
                fc["Date"] = pd.to_datetime(fc["Date"])
                fig4 = px.area(fc, x="Date", y="Predicted_Sales",
                               title="Dự báo nhu cầu tổng",
                               labels={"Predicted_Sales": "Doanh số dự báo ($)"})
                fig4.update_layout(height=360)
                st.plotly_chart(fig4, use_container_width=True)
else:
    # Setup guide
    st.info("Chào mừng! Hãy bắt đầu bằng cách tải dữ liệu lên hệ thống.")
    st.subheader("Hướng dẫn bắt đầu")
    steps = [
        ("📁", "Bước 1 — Tải dữ liệu", "Upload AdidasSalesdata.xlsx", "pages/01_Data_Upload.py"),
        ("🤖", "Bước 2 — Huấn luyện model", "Train ML model trên trang ML Forecasting", "pages/03_ML_Forecasting.py"),
        ("🔮", "Bước 3 — Tạo dự báo", "Generate Demand Forecast", "pages/03_ML_Forecasting.py"),
        ("📅", "Bước 4 — Xem SKU Forecast", "Chọn ngày để xem chi tiết SKU", "pages/06_SKU_Daily_Forecast.py"),
    ]
    for icon, title, detail, page in steps:
        with st.container(border=True):
            c1, c2, c3 = st.columns([0.06, 0.76, 0.18])
            c1.markdown(f"## {icon}")
            with c2:
                st.markdown(f"**{title}**")
                st.caption(detail)
            c3.page_link(page, label="Đi tới →")

if __name__ == "__main__":
    pass
