import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from utils.onboarding import show_progress_bar

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="WMS - Warehouse Management System",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Session state defaults ─────────────────────────────────────────────────────
_defaults = {
    "sales_data": None,
    "product_metadata": None,
    "ml_model": None,
    "forecasts": None,
    "processed_ml_data": None,
    "label_encoders": None,
    "scaler": None,
    "feature_names": None,
    "model_metrics": None,
    "predictions": None,
    "active_model_version": None,
    "user_role": None,
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Role definitions ───────────────────────────────────────────────────────────
ROLES = {
    "🏭 Quản lý kho": {
        "key": "warehouse",
        "desc": "Theo dõi tồn kho, dự đoán nhu cầu, lập kế hoạch nhập hàng.",
        "quick_pages": [
            ("📊 Inventory Dashboard", "pages/02_Inventory_Dashboard.py"),
            ("🔮 Demand Predictions", "pages/04_Demand_Predictions.py"),
            ("📅 SKU Daily Forecast", "pages/06_SKU_Daily_Forecast.py"),
        ],
    },
    "📊 Phân tích dữ liệu": {
        "key": "analyst",
        "desc": "Huấn luyện mô hình, so sánh hiệu suất, tối ưu dự đoán.",
        "quick_pages": [
            ("🤖 ML Forecasting", "pages/03_ML_Forecasting.py"),
            ("🗂️ Model Management", "pages/05_Model_Management.py"),
            ("📅 SKU Daily Forecast", "pages/06_SKU_Daily_Forecast.py"),
        ],
    },
    "🛒 Nhân viên mua hàng": {
        "key": "buyer",
        "desc": "Xem dự báo SKU theo ngày, lập kế hoạch đặt hàng.",
        "quick_pages": [
            ("📅 SKU Daily Forecast", "pages/06_SKU_Daily_Forecast.py"),
            ("🔮 Demand Predictions", "pages/04_Demand_Predictions.py"),
            ("📊 Inventory Dashboard", "pages/02_Inventory_Dashboard.py"),
        ],
    },
    "👔 Giám đốc vận hành": {
        "key": "executive",
        "desc": "Tổng quan hiệu suất, KPI và xu hướng doanh số.",
        "quick_pages": [
            ("📊 Inventory Dashboard", "pages/02_Inventory_Dashboard.py"),
            ("🔮 Demand Predictions", "pages/04_Demand_Predictions.py"),
            ("🤖 ML Forecasting", "pages/03_ML_Forecasting.py"),
        ],
    },
}


def render_sidebar():
    st.sidebar.title("📦 WMS")
    st.sidebar.markdown("---")

    # Role selector
    st.sidebar.subheader("Vai trò của bạn")
    role_options = ["— Chọn vai trò —"] + list(ROLES.keys())
    current_role = st.session_state.user_role
    default_idx = (list(ROLES.keys()).index(current_role) + 1) if current_role in ROLES else 0
    selected = st.sidebar.selectbox(
        "Chọn vai trò",
        role_options,
        index=default_idx,
        label_visibility="collapsed",
    )
    if selected != "— Chọn vai trò —":
        st.session_state.user_role = selected
    elif selected == "— Chọn vai trò —":
        st.session_state.user_role = None

    st.sidebar.markdown("---")
    st.sidebar.subheader("Trang")
    st.sidebar.page_link("app.py",                          label="🏠 Tổng quan")
    st.sidebar.page_link("pages/01_Data_Upload.py",         label="📁 Tải dữ liệu")
    st.sidebar.page_link("pages/02_Inventory_Dashboard.py", label="📊 Inventory Dashboard")
    st.sidebar.page_link("pages/03_ML_Forecasting.py",      label="🤖 ML Forecasting")
    st.sidebar.page_link("pages/04_Demand_Predictions.py",  label="🔮 Demand Predictions")
    st.sidebar.page_link("pages/06_SKU_Daily_Forecast.py",  label="📅 SKU Daily Forecast")
    st.sidebar.page_link("pages/05_Model_Management.py",    label="🗂️ Model Management")

    show_progress_bar()


def render_setup_guide():
    """Show when no data is loaded yet."""
    st.info("Chào mừng! Hãy bắt đầu bằng cách tải dữ liệu lên hệ thống.")

    st.markdown("### Hướng dẫn bắt đầu nhanh")

    steps = [
        ("📁", "Bước 1 — Tải dữ liệu",
         "Upload file AdidasSalesdata.xlsx (dữ liệu bán hàng) "
         "và adidas_usa.csv (thông tin sản phẩm).",
         "pages/01_Data_Upload.py"),
        ("🤖", "Bước 2 — Huấn luyện mô hình",
         "Vào trang ML Forecasting, chọn thuật toán và nhấn Train & Save ML Model.",
         "pages/03_ML_Forecasting.py"),
        ("🔮", "Bước 3 — Tạo dự đoán",
         "Nhấn Generate Demand Forecast để sinh dự báo nhu cầu cho các ngày tới.",
         "pages/03_ML_Forecasting.py"),
        ("📅", "Bước 4 — Xem dự báo SKU",
         "Chọn ngày bất kỳ để xem danh sách SKU và biến động theo danh mục.",
         "pages/06_SKU_Daily_Forecast.py"),
    ]

    for icon, title, detail, page in steps:
        with st.container(border=True):
            c1, c2, c3 = st.columns([0.07, 0.75, 0.18])
            with c1:
                st.markdown(f"## {icon}")
            with c2:
                st.markdown(f"**{title}**")
                st.caption(detail)
            with c3:
                st.page_link(page, label="Đi tới →")


def render_dashboard():
    """Main KPI dashboard shown when data is loaded."""
    sales_data = st.session_state.sales_data

    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        n_sku = sales_data["Product"].nunique() if "Product" in sales_data.columns else 0
        st.metric("Tổng SKU", f"{n_sku:,}")
    with col2:
        total_sales = sales_data["Total Sales"].sum() if "Total Sales" in sales_data.columns else 0
        st.metric("Tổng doanh số", f"${total_sales:,.0f}")
    with col3:
        units_sold = sales_data["Units Sold"].sum() if "Units Sold" in sales_data.columns else 0
        st.metric("Tổng đơn vị bán", f"{units_sold:,.0f}")
    with col4:
        if st.session_state.ml_model and st.session_state.model_metrics:
            acc = st.session_state.model_metrics.get("test_r2", 0) * 100
            st.metric("Độ chính xác model", f"{acc:.1f}%")
        else:
            st.metric("Độ chính xác model", "—")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        if "Invoice Date" in sales_data.columns:
            try:
                sales_by_date = sales_data.groupby("Invoice Date")["Total Sales"].sum().reset_index()
                fig = px.line(sales_by_date, x="Invoice Date", y="Total Sales",
                              title="Xu hướng doanh số theo thời gian",
                              labels={"Total Sales": "Doanh số ($)"})
                fig.update_layout(height=380)
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                st.info("Không thể vẽ biểu đồ xu hướng.")

    with col2:
        if "Product" in sales_data.columns:
            try:
                top_products = (
                    sales_data.groupby("Product")["Total Sales"]
                    .sum().sort_values(ascending=False).head(10)
                )
                fig = px.bar(x=top_products.values, y=top_products.index,
                             orientation="h",
                             title="Top 10 sản phẩm theo doanh số",
                             labels={"x": "Doanh số ($)", "y": "Sản phẩm"},
                             color=top_products.values,
                             color_continuous_scale="Blues")
                fig.update_layout(height=380, coloraxis_showscale=False)
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                st.info("Không thể vẽ biểu đồ sản phẩm.")


def render_role_quicklinks(role_name: str):
    """Show role-specific quick-access links."""
    role = ROLES[role_name]
    st.markdown(f"### Truy cập nhanh cho **{role_name}**")
    st.caption(role["desc"])
    cols = st.columns(len(role["quick_pages"]))
    for col, (label, page) in zip(cols, role["quick_pages"]):
        with col:
            with st.container(border=True):
                st.page_link(page, label=label)


def main():
    render_sidebar()

    st.title("🏢 Warehouse Management System")
    st.markdown("Hệ thống quản lý kho tích hợp dự báo nhu cầu bằng Machine Learning.")

    # Role quick links
    if st.session_state.user_role and st.session_state.user_role in ROLES:
        render_role_quicklinks(st.session_state.user_role)
        st.markdown("---")
    else:
        st.markdown(
            "> Chọn **vai trò của bạn** ở sidebar để xem truy cập nhanh phù hợp."
        )
        st.markdown("---")

    # Main content
    if st.session_state.sales_data is None:
        render_setup_guide()
    else:
        render_dashboard()


if __name__ == "__main__":
    main()
