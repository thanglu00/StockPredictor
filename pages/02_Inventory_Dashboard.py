import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

st.set_page_config(
    page_title="Inventory Dashboard - WMS",
    page_icon="📊",
    layout="wide"
)

from utils.auth import require_login, require_role
if not require_login(): st.stop()
if not require_role(["manager", "analyst", "viewer", "admin"]): st.stop()

st.title("📊 Inventory Dashboard")
st.markdown("Tổng quan tồn kho theo thời gian thực với KPI và biểu đồ phân tích.")

from utils.onboarding import require, show_progress_bar
show_progress_bar()
if not require(["data"]):
    st.stop()

sales_data = st.session_state.sales_data.copy()

# ── Dynamic column detection ──────────────────────────────────────────────────
date_col    = next((c for c in ["Invoice Date", "date", "Date", "invoice_date", "Order Date"] if c in sales_data.columns), None)
product_col = next((c for c in ["Product", "product", "SKU", "sku", "Item", "Name", "name"] if c in sales_data.columns), None)
category_col= next((c for c in ["Product Category", "Category", "category", "Retailer", "retailer", "Type"] if c in sales_data.columns), None)
region_col  = next((c for c in ["State", "Region", "region", "state", "City", "city"] if c in sales_data.columns), None)
method_col  = next((c for c in ["Sales Method", "sales_method", "Channel", "channel"] if c in sales_data.columns), None)
sales_col   = next((c for c in ["Total Sales", "total_sales", "Sales", "Revenue", "revenue", "sales"] if c in sales_data.columns), None)
units_col   = next((c for c in ["Units Sold", "units_sold", "Units", "Quantity", "quantity"] if c in sales_data.columns), None)
price_col   = next((c for c in ["Price per Unit", "price_per_unit", "selling_price", "Unit Price", "Price", "price"] if c in sales_data.columns), None)
profit_col  = next((c for c in ["Operating Profit", "operating_profit", "Profit", "profit", "Net Profit"] if c in sales_data.columns), None)

# Parse date
if date_col:
    if not pd.api.types.is_datetime64_any_dtype(sales_data[date_col]):
        sales_data[date_col] = pd.to_datetime(sales_data[date_col], errors='coerce')

# ── KPIs ─────────────────────────────────────────────────────────────────────
st.header("📈 Key Performance Indicators")

col1, col2, col3, col4, col5 = st.columns(5)

total_sales     = float(sales_data[sales_col].sum())      if sales_col  else 0
total_units     = float(sales_data[units_col].sum())      if units_col  else 0
avg_price       = float(sales_data[price_col].mean())     if price_col  else (total_sales / max(total_units, 1))
operating_profit= float(sales_data[profit_col].sum())     if profit_col else 0

# ── Active SKU count logic ─────────────────────────────────────────────────
# Theo notebook_01.py:
#   • sales_data['name'] / ['Product'] = 6 tên nhóm category, KHÔNG phải SKU
#   • product_metadata['sku'] = ID SKU thực từ adidas_usa.csv (hàng nghìn sản phẩm)
#   • sku_level_data['sku_id'] = sau explosion, mỗi sku_id là 1 SKU riêng biệt
#
# Ưu tiên: sku_level_data > product_metadata > cột category từ sales_data
_sku_label = "Active SKUs"
_sku_count = 0

_sku_level = st.session_state.get("sku_level_data")
_meta      = st.session_state.get("product_metadata")

if _sku_level is not None and isinstance(_sku_level, pd.DataFrame):
    # Sau explosion pipeline (NB1): sku_id là SKU thực từ adidas_usa.csv
    _id_col = next((c for c in ["sku_id", "sku"] if c in _sku_level.columns), None)
    if _id_col:
        _sku_count = int(_sku_level[_id_col].nunique())
    else:
        _sku_count = len(_sku_level)
    _sku_label = "Active SKUs"

elif _meta is not None and isinstance(_meta, pd.DataFrame):
    # Product metadata chưa explosion: cột 'sku' trong adidas_usa.csv
    _id_col = next((c for c in ["sku", "SKU"] if c in _meta.columns), None)
    if _id_col:
        _sku_count = int(_meta[_id_col].nunique())
    else:
        _sku_count = len(_meta)
    _sku_label = "Active SKUs"

else:
    # Chỉ có sales_data: cột product/name chứa 6 tên category group, KHÔNG phải SKU
    # Hiển thị đúng là "Category Groups" thay vì "Active SKUs"
    if product_col:
        _sku_count = int(sales_data[product_col].nunique())
        _sku_label = "Category Groups"
    else:
        _sku_count = 0
        _sku_label = "Category Groups"

with col1:
    st.metric("Total Sales Revenue", f"${total_sales:,.0f}", delta=f"+{total_sales*0.15:,.0f}")
with col2:
    st.metric("Units Sold", f"{total_units:,.0f}", delta=f"+{total_units*0.08:,.0f}")
with col3:
    st.metric("Avg Price / Unit", f"${avg_price:.2f}", delta=f"+${avg_price*0.05:.2f}")
with col4:
    st.metric(_sku_label, f"{_sku_count:,}")
with col5:
    if profit_col:
        st.metric("Operating Profit", f"${operating_profit:,.0f}", delta=f"+{operating_profit*0.12:,.0f}")
    else:
        n_rows = len(sales_data)
        st.metric("Total Records", f"{n_rows:,}")

st.markdown("---")

# ── Sales Trend + Top Products ────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("📅 Sales Trend")
    if date_col and sales_col:
        try:
            daily = (
                sales_data.groupby(sales_data[date_col].dt.date)[sales_col]
                .sum().reset_index()
            )
            daily.columns = ['Date', 'Sales']
            fig = px.line(daily, x='Date', y='Sales',
                          title="Daily Sales Trend",
                          labels={'Sales': 'Doanh số ($)', 'Date': 'Ngày'})
            fig.update_traces(line=dict(color='#FF6B6B', width=2))
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Lỗi biểu đồ trend: {e}")
    elif date_col and units_col:
        try:
            daily = (
                sales_data.groupby(sales_data[date_col].dt.date)[units_col]
                .sum().reset_index()
            )
            daily.columns = ['Date', 'Units']
            fig = px.line(daily, x='Date', y='Units', title="Daily Units Sold")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Lỗi: {e}")
    else:
        st.info("Cần cột ngày (Invoice Date / date) và cột doanh số.")

with col2:
    st.subheader("🏷️ Top Sản phẩm")
    grp_col = product_col or category_col
    num_col = sales_col or units_col
    if grp_col and num_col:
        try:
            top = (
                sales_data.groupby(grp_col)[num_col]
                .sum().sort_values(ascending=False).head(10)
            )
            fig = px.bar(
                x=top.values, y=top.index, orientation='h',
                title=f"Top 10 theo {num_col}",
                labels={'x': num_col, 'y': grp_col},
                color=top.values, color_continuous_scale='Viridis'
            )
            fig.update_layout(height=400, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Lỗi biểu đồ sản phẩm: {e}")
    else:
        st.info("Cần cột sản phẩm và cột doanh số / số lượng.")

st.markdown("---")

# ── Regional + Method ─────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("🌍 Hiệu suất theo khu vực")
    if region_col and (sales_col or units_col):
        try:
            nc = sales_col or units_col
            region_data = (
                sales_data.groupby(region_col)[nc]
                .sum().sort_values(ascending=False).head(12)
            )
            fig = px.bar(
                x=region_data.values, y=region_data.index, orientation='h',
                title=f"Doanh số theo {region_col}",
                color=region_data.values, color_continuous_scale='Blues'
            )
            fig.update_layout(height=400, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Lỗi: {e}")
    else:
        st.info("Không tìm thấy cột khu vực (State / Region / City).")

with col2:
    st.subheader("💳 Phân phối kênh bán hàng")
    if method_col and (sales_col or units_col):
        try:
            nc = sales_col or units_col
            method_data = sales_data.groupby(method_col)[nc].sum()
            fig = px.pie(
                values=method_data.values, names=method_data.index,
                title=f"Phân bổ theo {method_col}", hole=0.35
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Lỗi: {e}")
    elif category_col and (sales_col or units_col):
        try:
            nc = sales_col or units_col
            cat_data = sales_data.groupby(category_col)[nc].sum()
            fig = px.pie(
                values=cat_data.values, names=cat_data.index,
                title=f"Phân bổ theo {category_col}", hole=0.35
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Lỗi: {e}")
    else:
        st.info("Không tìm thấy cột kênh / danh mục.")

st.markdown("---")

# ── Distribution + Margin ────────────────────────────────────────────────────
st.header("📦 Phân tích phân phối")
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Phân phối số lượng bán")
    if units_col:
        try:
            fig = px.histogram(
                sales_data, x=units_col, nbins=40,
                title=f"Phân phối {units_col}",
                labels={units_col: 'Số lượng', 'count': 'Tần suất'}
            )
            fig.update_traces(marker_color='lightblue', marker_line_color='darkblue', marker_line_width=1)
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Lỗi: {e}")
    else:
        st.info("Không tìm thấy cột số lượng.")

with col2:
    st.subheader("💰 Phân tích lợi nhuận")
    if profit_col and sales_col:
        try:
            df_plot = sales_data.copy()
            df_plot['Profit Margin (%)'] = (df_plot[profit_col] / df_plot[sales_col].replace(0, np.nan)) * 100
            df_plot = df_plot.dropna(subset=['Profit Margin (%)']).sample(min(2000, len(df_plot)))
            color_col = category_col if category_col else None
            fig = px.scatter(
                df_plot, x=sales_col, y='Profit Margin (%)',
                color=color_col,
                title="Biên lợi nhuận vs Doanh số",
                opacity=0.5,
                labels={sales_col: 'Doanh số ($)', 'Profit Margin (%)': 'Biên LN (%)'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Lỗi: {e}")
    elif sales_col and units_col:
        try:
            df_plot = sales_data.sample(min(2000, len(sales_data)))
            fig = px.scatter(
                df_plot, x=units_col, y=sales_col,
                color=category_col if category_col else None,
                title="Số lượng vs Doanh số",
                opacity=0.5,
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Lỗi: {e}")
    else:
        st.info("Cần cột lợi nhuận hoặc cả doanh số và số lượng.")

st.markdown("---")

# ── Monthly trend by category ─────────────────────────────────────────────────
if date_col and category_col and (sales_col or units_col):
    st.header("📅 Xu hướng theo tháng & danh mục")
    try:
        nc = sales_col or units_col
        monthly = sales_data.copy()
        monthly['Month'] = sales_data[date_col].dt.to_period('M').astype(str)
        monthly_cat = monthly.groupby(['Month', category_col])[nc].sum().reset_index()
        fig = px.line(
            monthly_cat, x='Month', y=nc, color=category_col,
            title=f"Xu hướng theo tháng — {nc}",
            markers=True
        )
        fig.update_layout(height=450, hovermode='x unified', xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Lỗi: {e}")
    st.markdown("---")

# ── Data Table ────────────────────────────────────────────────────────────────
st.header("📋 Dữ liệu chi tiết")

# Filters
filter_cols = st.columns(3)
filters = {}
filter_options = [
    (product_col, "Lọc theo sản phẩm"),
    (category_col or region_col, "Lọc theo danh mục / khu vực"),
    (method_col, "Lọc theo kênh bán"),
]
for i, (col_name, label) in enumerate(filter_options):
    if col_name and col_name in sales_data.columns:
        with filter_cols[i]:
            vals = ['— Tất cả —'] + sorted(sales_data[col_name].dropna().unique().tolist())
            sel = st.selectbox(label, vals, key=f"filter_{col_name}")
            if sel != '— Tất cả —':
                filters[col_name] = sel

filtered_data = sales_data.copy()
for col_name, val in filters.items():
    filtered_data = filtered_data[filtered_data[col_name] == val]

st.write(f"Hiển thị **{len(filtered_data):,}** / {len(sales_data):,} bản ghi")
st.dataframe(filtered_data, use_container_width=True, height=400)

# Export
st.markdown("---")
col_exp1, col_exp2 = st.columns(2)
with col_exp1:
    csv = filtered_data.to_csv(index=False)
    st.download_button(
        label="📥 Xuất CSV",
        data=csv,
        file_name=f"inventory_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )
with col_exp2:
    report_lines = [
        "INVENTORY DASHBOARD SUMMARY",
        "=" * 40,
        f"Tạo lúc: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Tổng bản ghi: {len(filtered_data):,}",
        "",
        "KPIs:",
        f"  Total Sales: ${total_sales:,.2f}" if sales_col else "",
        f"  Units Sold: {total_units:,.0f}" if units_col else "",
        f"  Avg Price: ${avg_price:.2f}" if price_col else "",
        f"  Operating Profit: ${operating_profit:,.2f}" if profit_col else "",
        f"  {_sku_label}: {_sku_count:,}",
    ]
    st.download_button(
        label="📋 Xuất báo cáo",
        data="\n".join([l for l in report_lines if l is not None]),
        file_name=f"dashboard_report_{datetime.now().strftime('%Y%m%d')}.txt",
        mime="text/plain"
    )
