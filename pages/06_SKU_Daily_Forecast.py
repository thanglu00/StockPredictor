import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
from datetime import datetime, timedelta, date
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="SKU Daily Forecast - WMS",
    page_icon="📅",
    layout="wide"
)

from utils.auth import require_login, require_role, audit
if not require_login(): st.stop()
if not require_role(["manager", "analyst", "viewer", "admin"]): st.stop()

st.title("📅 SKU Daily Forecast Review")
st.markdown("Chọn ngày để xem dự đoán chi tiết từng SKU và biến động danh mục hàng hoá.")

from utils.onboarding import require, show_progress_bar
show_progress_bar()
if not require(["data", "model", "forecast"]):
    st.stop()

sales_data: pd.DataFrame = st.session_state.sales_data.copy()
forecasts: pd.DataFrame = st.session_state.forecasts.copy()
forecasts["Date"] = pd.to_datetime(forecasts["Date"])

# ── Pre-compute SKU statistics from historical data ───────────────────────────
if "Invoice Date" in sales_data.columns:
    sales_data["Invoice Date"] = pd.to_datetime(sales_data["Invoice Date"], errors="coerce")

# Detect product / category / numeric columns dynamically
product_col  = next((c for c in ["Product", "product", "SKU", "Item", "sku"] if c in sales_data.columns), None)
category_col = next((c for c in ["Product Category", "Category", "product_category", "Retailer", "category"] if c in sales_data.columns), None)
region_col   = next((c for c in ["Region", "State", "region"] if c in sales_data.columns), None)
sales_col    = next((c for c in ["Total Sales", "total_sales", "Sales", "Revenue", "revenue"] if c in sales_data.columns), None)
units_col    = next((c for c in ["Units Sold", "units_sold", "Units", "Quantity", "quantity"] if c in sales_data.columns), None)
price_col    = next((c for c in ["Price per Unit", "price_per_unit", "selling_price", "Unit Price", "Price"] if c in sales_data.columns), None)
profit_col   = next((c for c in ["Operating Profit", "operating_profit", "Profit", "profit"] if c in sales_data.columns), None)


def build_sku_profile(sales: pd.DataFrame) -> pd.DataFrame:
    """Aggregate historical data to per-SKU profile — works with any column naming."""
    grp_cols = [c for c in [product_col, category_col, region_col] if c is not None]
    if not grp_cols:
        return pd.DataFrame()

    # Build agg dict from columns that actually exist
    agg: dict = {}
    if sales_col and sales_col in sales.columns:
        agg[sales_col] = ["sum", "mean"]
    if units_col and units_col in sales.columns:
        agg[units_col] = ["sum", "mean"]
    if price_col and price_col in sales.columns:
        agg[price_col] = "mean"
    if profit_col and profit_col in sales.columns:
        agg[profit_col] = "sum"

    if not agg:
        # No numeric columns – nothing to aggregate
        return pd.DataFrame()

    profile = sales.groupby(grp_cols).agg(agg)
    profile.columns = ["_".join(c).strip("_") if isinstance(c, tuple) else c for c in profile.columns]
    profile = profile.reset_index()

    # Normalised keys used downstream
    s_sum_col = f"{sales_col}_sum"  if sales_col else None
    s_mean_col = f"{sales_col}_mean" if sales_col else None
    u_mean_col = f"{units_col}_mean" if units_col else None
    p_mean_col = f"{price_col}_mean" if price_col else None

    # sales_share (falls back to uniform if no sales column)
    if s_sum_col and s_sum_col in profile.columns:
        total = profile[s_sum_col].sum()
        profile["sales_share"] = profile[s_sum_col] / total if total > 0 else 1 / len(profile)
        profile["_sales_sum"] = profile[s_sum_col]
        profile["_sales_mean"] = profile[s_mean_col] if s_mean_col in profile.columns else 0
    elif units_col and f"{units_col}_sum" in profile.columns:
        total = profile[f"{units_col}_sum"].sum()
        profile["sales_share"] = profile[f"{units_col}_sum"] / total if total > 0 else 1 / len(profile)
        profile["_sales_sum"] = profile[f"{units_col}_sum"]
        profile["_sales_mean"] = profile[u_mean_col] if u_mean_col and u_mean_col in profile.columns else 0
    else:
        profile["sales_share"] = 1 / len(profile)
        profile["_sales_sum"] = 0
        profile["_sales_mean"] = 0

    # avg_price
    if p_mean_col and p_mean_col in profile.columns:
        profile["avg_price"] = profile[p_mean_col].replace(0, 1)
    elif s_mean_col and u_mean_col and s_mean_col in profile.columns and u_mean_col in profile.columns:
        profile["avg_price"] = (profile[s_mean_col] / profile[u_mean_col].replace(0, 1)).replace(0, 1)
    else:
        profile["avg_price"] = 50.0  # fallback

    # Expose raw sum cols for downstream with consistent names
    if units_col and f"{units_col}_sum" in profile.columns:
        profile["_units_sum"] = profile[f"{units_col}_sum"]
    else:
        profile["_units_sum"] = 0

    return profile


sku_profile = build_sku_profile(sales_data)

if sku_profile.empty or product_col is None:
    st.error("Không tìm thấy cột sản phẩm trong dữ liệu (Product / SKU / Item). Vui lòng kiểm tra lại file upload.")
    st.stop()


def predict_sku_for_date(target_date: date, profile: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    """Distribute total predicted sales across SKUs for a specific date."""
    target_ts = pd.Timestamp(target_date)
    row = fc[fc["Date"] == target_ts]
    if row.empty:
        return pd.DataFrame()

    total_predicted = float(row["Predicted_Sales"].iloc[0])
    df = profile.copy()
    df["Predicted Sales ($)"] = (df["sales_share"] * total_predicted).round(2)
    df["Predicted Units"]      = (df["Predicted Sales ($)"] / df["avg_price"].replace(0, 1)).round(0).astype(int)

    rename = {product_col: "SKU / Product"}
    if category_col:
        rename[category_col] = "Category"
    if region_col:
        rename[region_col] = "Region"
    df = df.rename(columns=rename)

    keep = [c for c in ["SKU / Product", "Category", "Region",
                         "Predicted Sales ($)", "Predicted Units",
                         "_sales_sum", "_units_sum"] if c in df.columns]
    df = df[keep].rename(columns={
        "_sales_sum": "Historical Sales ($)",
        "_units_sum": "Historical Units"
    })
    df = df.sort_values("Predicted Sales ($)", ascending=False).reset_index(drop=True)
    df.index += 1
    return df


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 – Date picker + SKU table
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.header("🔍 Dự đoán SKU theo ngày")

fc_min = forecasts["Date"].min().date()
fc_max = forecasts["Date"].max().date()

col_date, col_info = st.columns([2, 3])
with col_date:
    selected_date = st.date_input(
        "Chọn ngày dự đoán",
        value=fc_min,
        min_value=fc_min,
        max_value=fc_max,
        help=f"Khoảng dự đoán: {fc_min} → {fc_max}"
    )

with col_info:
    ts_sel = pd.Timestamp(selected_date)
    fc_row = forecasts[forecasts["Date"] == ts_sel]
    total_pred = 0.0
    if not fc_row.empty:
        total_pred = float(fc_row["Predicted_Sales"].iloc[0])
        st.metric("Tổng doanh số dự đoán ngày này", f"${total_pred:,.0f}")
        day_name = ts_sel.strftime("%A, %d/%m/%Y")
        st.caption(f"📅 {day_name}")

sku_table = predict_sku_for_date(selected_date, sku_profile, forecasts)

if sku_table.empty:
    st.warning("Ngày đã chọn không nằm trong khoảng dự đoán.")
else:
    # Optional filters
    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        if "Category" in sku_table.columns:
            cats = ["— Tất cả —"] + sorted(sku_table["Category"].dropna().unique().tolist())
            sel_cat = st.selectbox("Lọc theo danh mục", cats)
            if sel_cat != "— Tất cả —":
                sku_table = sku_table[sku_table["Category"] == sel_cat]
    with filter_col2:
        if "Region" in sku_table.columns:
            regions = ["— Tất cả —"] + sorted(sku_table["Region"].dropna().unique().tolist())
            sel_region = st.selectbox("Lọc theo khu vực", regions)
            if sel_region != "— Tất cả —":
                sku_table = sku_table[sku_table["Region"] == sel_region]

    st.subheader(f"📋 Danh sách SKU dự đoán – {selected_date.strftime('%d/%m/%Y')}")
    st.dataframe(sku_table, use_container_width=True)

    # ── Excel download ──────────────────────────────────────────────────────
    def to_excel(df: pd.DataFrame, selected_date: date, total_pred: float) -> bytes:
        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            # Sheet 1: SKU list
            df.to_excel(writer, sheet_name="SKU Forecast", index=True)

            # Sheet 2: Summary
            summary = pd.DataFrame({
                "Thông tin": ["Ngày dự đoán", "Tổng doanh số dự đoán ($)", "Số SKU", "Nguồn model"],
                "Giá trị": [
                    selected_date.strftime("%d/%m/%Y"),
                    f"${total_pred:,.0f}",
                    len(df),
                    st.session_state.get("active_model_version", "N/A"),
                ]
            })
            summary.to_excel(writer, sheet_name="Summary", index=False)

            # Auto-width columns on Sheet 1
            ws = writer.sheets["SKU Forecast"]
            for col_cells in ws.columns:
                max_len = max((len(str(cell.value)) for cell in col_cells if cell.value), default=10)
                ws.column_dimensions[col_cells[0].column_letter].width = min(max_len + 4, 40)

        return output.getvalue()

    excel_bytes = to_excel(sku_table, selected_date, total_pred)
    st.download_button(
        label="📥 Tải xuống Excel",
        data=excel_bytes,
        file_name=f"SKU_forecast_{selected_date.strftime('%Y%m%d')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 – Category fluctuation charts (week / month)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.header("📊 Biến động theo danh mục hàng hoá")

if category_col is None:
    st.info("Không tìm thấy cột danh mục (Category / Product Category / Retailer) trong dữ liệu.")
else:
    period_choice = st.radio(
        "Khoảng thời gian xem biến động",
        ["1 tuần tới", "1 tháng tới"],
        horizontal=True
    )
    days_ahead = 7 if period_choice == "1 tuần tới" else 30

    # Slice forecast window
    today = datetime.now().date()
    end_date = today + timedelta(days=days_ahead)
    fc_window = forecasts[
        (forecasts["Date"].dt.date >= today) &
        (forecasts["Date"].dt.date <= end_date)
    ].copy()

    if fc_window.empty:
        fc_window = forecasts.head(days_ahead).copy()

    # Category share from historical data (use detected column)
    _cat_num_col = sales_col or units_col
    if _cat_num_col and _cat_num_col in sales_data.columns:
        cat_share = (
            sales_data.groupby(category_col)[_cat_num_col]
            .sum()
            .reset_index()
            .rename(columns={_cat_num_col: "_cat_val"})
        )
    else:
        cat_share = (
            sales_data.groupby(category_col)
            .size()
            .reset_index(name="_cat_val")
        )
    cat_share["share"] = cat_share["_cat_val"] / cat_share["_cat_val"].sum()

    # Build category-level daily forecast
    rows = []
    for _, fc_row in fc_window.iterrows():
        for _, cat_row in cat_share.iterrows():
            rows.append({
                "Date": fc_row["Date"],
                "Category": cat_row[category_col],
                "Predicted Sales ($)": round(fc_row["Predicted_Sales"] * cat_row["share"], 2),
            })

    cat_fc_df = pd.DataFrame(rows)

    # ── Chart 1: Stacked area by category ────────────────────────────────────
    st.subheader(f"📈 Dự đoán doanh số theo danh mục – {period_choice}")

    fig_area = px.area(
        cat_fc_df,
        x="Date",
        y="Predicted Sales ($)",
        color="Category",
        title=f"Biến động doanh số theo danh mục ({period_choice})",
        labels={"Predicted Sales ($)": "Doanh số dự đoán ($)", "Date": "Ngày"},
    )
    fig_area.update_layout(height=450, hovermode="x unified", legend_title_text="Danh mục")
    st.plotly_chart(fig_area, use_container_width=True)

    # ── Chart 2: Category share on selected date (pie) ────────────────────────
    col_pie, col_bar = st.columns(2)

    with col_pie:
        st.subheader("🥧 Tỷ trọng danh mục ngày đã chọn")
        day_cat = cat_fc_df[cat_fc_df["Date"] == pd.Timestamp(selected_date)]
        if not day_cat.empty:
            fig_pie = px.pie(
                day_cat,
                names="Category",
                values="Predicted Sales ($)",
                title=f"Tỷ trọng – {selected_date.strftime('%d/%m/%Y')}",
                hole=0.4,
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            fig_pie.update_layout(height=400)
            st.plotly_chart(fig_pie, use_container_width=True)

    with col_bar:
        st.subheader("📊 Tổng dự đoán theo danh mục")
        cat_total = cat_fc_df.groupby("Category")["Predicted Sales ($)"].sum().reset_index()
        cat_total = cat_total.sort_values("Predicted Sales ($)", ascending=True)
        fig_bar = px.bar(
            cat_total,
            x="Predicted Sales ($)",
            y="Category",
            orientation="h",
            title=f"Tổng doanh số dự đoán – {period_choice}",
            labels={"Predicted Sales ($)": "Doanh số dự đoán ($)"},
            color="Predicted Sales ($)",
            color_continuous_scale="Blues",
        )
        fig_bar.update_layout(height=400, coloraxis_showscale=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Chart 3: Top-N SKUs within selected category ──────────────────────────
    st.markdown("---")
    st.subheader("🔎 Mặt hàng nổi bật trong danh mục")

    all_cats = sorted(cat_share[category_col].dropna().unique().tolist())
    focus_cat = st.selectbox("Chọn danh mục để xem chi tiết SKU", all_cats)

    cat_sku_data = sku_profile[sku_profile[category_col] == focus_cat].copy()
    if cat_sku_data.empty:
        st.info("Không có SKU nào trong danh mục này.")
    else:
        # Predicted sales for selected date window
        total_window = fc_window["Predicted_Sales"].sum()
        cat_window_share = float(cat_share.loc[cat_share[category_col] == focus_cat, "share"].values[0]) if focus_cat in cat_share[category_col].values else 0
        cat_total_window = total_window * cat_window_share

        _share_src = "_sales_sum" if "_sales_sum" in cat_sku_data.columns else "sales_share"
        cat_sku_data["cat_share"] = cat_sku_data[_share_src] / cat_sku_data[_share_src].sum()
        cat_sku_data["Predicted Sales ($)"] = (cat_sku_data["cat_share"] * cat_total_window).round(2)
        cat_sku_data = cat_sku_data.rename(columns={product_col: "SKU / Product"})
        cat_sku_data = cat_sku_data.sort_values("Predicted Sales ($)", ascending=False).head(15)

        fig_sku = px.bar(
            cat_sku_data,
            x="Predicted Sales ($)",
            y="SKU / Product",
            orientation="h",
            title=f"Top SKU dự đoán – {focus_cat} ({period_choice})",
            color="Predicted Sales ($)",
            color_continuous_scale="Oranges",
        )
        fig_sku.update_layout(height=max(350, len(cat_sku_data) * 28), coloraxis_showscale=False)
        st.plotly_chart(fig_sku, use_container_width=True)

    # ── Excel export for category view ───────────────────────────────────────
    st.markdown("---")
    def cat_to_excel(cat_df: pd.DataFrame, period: str) -> bytes:
        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            cat_df.to_excel(writer, sheet_name="Category Forecast", index=False)
            pivot = cat_df.pivot_table(
                index="Category",
                columns=pd.to_datetime(cat_df["Date"]).dt.strftime("%d/%m"),
                values="Predicted Sales ($)",
                aggfunc="sum"
            )
            pivot.to_excel(writer, sheet_name="Pivot by Date")
            for ws_name in writer.sheets:
                ws = writer.sheets[ws_name]
                for col_cells in ws.columns:
                    max_len = max((len(str(c.value)) for c in col_cells if c.value), default=10)
                    ws.column_dimensions[col_cells[0].column_letter].width = min(max_len + 4, 35)
        return output.getvalue()

    cat_excel = cat_to_excel(cat_fc_df, period_choice)
    st.download_button(
        label=f"📥 Tải Excel biến động danh mục ({period_choice})",
        data=cat_excel,
        file_name=f"category_forecast_{period_choice.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.subheader("📅 SKU Forecast Info")
st.sidebar.write(f"**Khoảng dự đoán:** {fc_min} → {fc_max}")
st.sidebar.write(f"**Tổng ngày:** {len(forecasts)}")
active_ver = st.session_state.get("active_model_version", "N/A")
st.sidebar.write(f"**Model version:** {active_ver}")
# Số SKU thực — ưu tiên sku_level_data > product_metadata > category fallback
_sl6 = st.session_state.get("sku_level_data")
_pm6 = st.session_state.get("product_metadata")
if _sl6 is not None and isinstance(_sl6, pd.DataFrame):
    _idc6 = next((c for c in ["sku_id", "sku"] if c in _sl6.columns), None)
    n_sku = int(_sl6[_idc6].nunique()) if _idc6 else len(_sl6)
    st.sidebar.write(f"**Số SKU:** {n_sku:,}")
elif _pm6 is not None and isinstance(_pm6, pd.DataFrame):
    _idc6 = next((c for c in ["sku", "SKU"] if c in _pm6.columns), None)
    n_sku = int(_pm6[_idc6].nunique()) if _idc6 else len(_pm6)
    st.sidebar.write(f"**Số SKU:** {n_sku:,}")
elif product_col:
    n_cat = int(sales_data[product_col].nunique())
    st.sidebar.write(f"**Category Groups:** {n_cat}")
if category_col and category_col != product_col:
    n_cat = int(sales_data[category_col].nunique())
    st.sidebar.write(f"**Số danh mục:** {n_cat}")
