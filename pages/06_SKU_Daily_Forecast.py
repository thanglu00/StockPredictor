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
st.markdown("Chọn ngày để xem dự đoán chi tiết từng mã SKU và biến động theo style/danh mục.")

from utils.onboarding import require, show_progress_bar
show_progress_bar()
if not require(["data", "model", "forecast"]):
    st.stop()

forecasts: pd.DataFrame = st.session_state.forecasts.copy()
forecasts["Date"] = pd.to_datetime(forecasts["Date"])

# ── Chọn nguồn dữ liệu: ưu tiên sku_level_data (mã SKU thực) ────────────────
_sku_lvl = st.session_state.get("sku_level_data")
if _sku_lvl is not None and isinstance(_sku_lvl, pd.DataFrame) and len(_sku_lvl) > 0:
    working_data  = _sku_lvl.copy()
    using_sku_lvl = True
else:
    working_data  = st.session_state.sales_data.copy()
    using_sku_lvl = False

# ── Detect columns ────────────────────────────────────────────────────────────
if using_sku_lvl:
    product_col  = next((c for c in ["sku_id", "sku", "SKU"] if c in working_data.columns), None)
    category_col = next((c for c in ["category_group", "category", "Category"] if c in working_data.columns), None)
    region_col   = next((c for c in ["region", "Region", "State", "state"] if c in working_data.columns), None)
    units_col    = next((c for c in ["units_sold", "Units Sold", "units", "quantity"] if c in working_data.columns), None)
    sales_col    = next((c for c in ["total_sales", "Total Sales", "sales", "revenue"] if c in working_data.columns), None)
    price_col    = next((c for c in ["selling_price", "price_per_unit", "Price per Unit"] if c in working_data.columns), None)
    date_col     = next((c for c in ["date", "invoice_date", "Date", "Invoice Date"] if c in working_data.columns), None)
    name_col     = next((c for c in ["name", "product_name"] if c in working_data.columns), None)
else:
    product_col  = next((c for c in ["Product", "product", "SKU", "Item", "sku"] if c in working_data.columns), None)
    category_col = next((c for c in ["Product Category", "Category", "product_category", "Retailer", "category"] if c in working_data.columns), None)
    region_col   = next((c for c in ["Region", "State", "region"] if c in working_data.columns), None)
    units_col    = next((c for c in ["Units Sold", "units_sold", "Units", "Quantity", "quantity"] if c in working_data.columns), None)
    sales_col    = next((c for c in ["Total Sales", "total_sales", "Sales", "Revenue", "revenue"] if c in working_data.columns), None)
    price_col    = next((c for c in ["Price per Unit", "price_per_unit", "selling_price", "Price"] if c in working_data.columns), None)
    date_col     = None
    name_col     = None

if using_sku_lvl:
    st.info(f"✅ Đang sử dụng dữ liệu SKU cụ thể: **{working_data[product_col].nunique():,} mã SKU** từ sku_level_data." if product_col else "✅ Đang sử dụng sku_level_data.")
else:
    st.warning("⚠️ Chưa có sku_level_data — đang hiển thị theo nhóm category. Hãy chạy bước Phân rã SKU ở trang Data Upload.")


def build_sku_profile(data: pd.DataFrame) -> pd.DataFrame:
    """
    Tạo profile cho từng SKU/category để phân bổ forecast.
    Khi dùng sku_level_data: group by [sku_id, category_group]
    Khi dùng sales_data gốc: group by [Product, ...]
    """
    grp_cols = [c for c in [product_col, category_col, region_col] if c is not None]
    if not grp_cols:
        return pd.DataFrame()

    agg: dict = {}
    if units_col and units_col in data.columns:
        agg[units_col] = ["sum", "mean"]
    if sales_col and sales_col in data.columns:
        agg[sales_col] = ["sum", "mean"]
    if price_col and price_col in data.columns:
        agg[price_col] = "mean"

    if not agg:
        return pd.DataFrame()

    profile = data.groupby(grp_cols).agg(agg)
    profile.columns = ["_".join(c).strip("_") if isinstance(c, tuple) else c for c in profile.columns]
    profile = profile.reset_index()

    u_sum = f"{units_col}_sum"  if units_col else None
    u_mean = f"{units_col}_mean" if units_col else None
    s_sum = f"{sales_col}_sum"  if sales_col else None
    s_mean = f"{sales_col}_mean" if sales_col else None
    p_mean = f"{price_col}_mean" if price_col else None

    # sales_share: dùng để phân bổ tổng forecast theo tỷ trọng lịch sử
    ref_col = (u_sum if u_sum and u_sum in profile.columns else
               s_sum if s_sum and s_sum in profile.columns else None)
    if ref_col:
        total = profile[ref_col].sum()
        profile["sales_share"] = profile[ref_col] / total if total > 0 else 1 / len(profile)
        profile["_ref_sum"] = profile[ref_col]
    else:
        profile["sales_share"] = 1 / len(profile)
        profile["_ref_sum"] = 0

    # avg_price để chuyển đổi $ → units
    if p_mean and p_mean in profile.columns:
        profile["avg_price"] = profile[p_mean].replace(0, 1)
    elif s_mean and u_mean and s_mean in profile.columns and u_mean in profile.columns:
        profile["avg_price"] = (profile[s_mean] / profile[u_mean].replace(0, 1)).replace(0, 1)
    else:
        profile["avg_price"] = 1.0

    profile["_units_sum"] = profile[u_sum] if u_sum and u_sum in profile.columns else 0
    profile["_sales_sum"] = profile[s_sum] if s_sum and s_sum in profile.columns else 0

    return profile


sku_profile = build_sku_profile(working_data)

if sku_profile.empty or product_col is None:
    st.error("Không tìm thấy cột SKU/sản phẩm trong dữ liệu.")
    st.stop()


def predict_sku_for_date(target_date: date, profile: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    """Phân bổ tổng doanh số dự đoán trong ngày xuống từng SKU cụ thể."""
    target_ts = pd.Timestamp(target_date)
    row = fc[fc["Date"] == target_ts]
    if row.empty:
        return pd.DataFrame()

    total_predicted = float(row["Predicted_Sales"].iloc[0])
    df = profile.copy()
    df["Predicted Sales ($)"] = (df["sales_share"] * total_predicted).round(2)
    df["Predicted Units"]     = (df["Predicted Sales ($)"] / df["avg_price"].replace(0, 1)).round(0).astype(int)

    label_sku = "Mã SKU" if using_sku_lvl else "Nhóm sản phẩm"
    rename = {product_col: label_sku}
    if category_col and category_col in df.columns:
        rename[category_col] = "Style / Danh mục"
    if region_col and region_col in df.columns:
        rename[region_col] = "Khu vực"
    df = df.rename(columns=rename)

    # Cột tên sản phẩm (nếu có, từ sku metadata)
    if name_col and name_col in df.columns:
        rename[name_col] = "Tên sản phẩm"
        df = df.rename(columns={name_col: "Tên sản phẩm"})

    keep_order = [label_sku, "Tên sản phẩm", "Style / Danh mục", "Khu vực",
                  "Predicted Sales ($)", "Predicted Units",
                  "_sales_sum", "_units_sum"]
    keep = [c for c in keep_order if c in df.columns]
    df = df[keep].rename(columns={
        "_sales_sum":  "Doanh số lịch sử ($)",
        "_units_sum":  "Units lịch sử",
    })
    df = df.sort_values("Predicted Sales ($)", ascending=False).reset_index(drop=True)
    df.index += 1
    return df


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 – Date picker + SKU table
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.header("🔍 Dự đoán từng mã SKU theo ngày")

fc_min = forecasts["Date"].min().date()
fc_max = forecasts["Date"].max().date()

col_date, col_info = st.columns([2, 3])
with col_date:
    selected_date = st.date_input(
        "Chọn ngày dự đoán",
        value=fc_min, min_value=fc_min, max_value=fc_max,
        help=f"Khoảng dự đoán: {fc_min} → {fc_max}"
    )

with col_info:
    ts_sel = pd.Timestamp(selected_date)
    fc_row = forecasts[forecasts["Date"] == ts_sel]
    total_pred = 0.0
    if not fc_row.empty:
        total_pred = float(fc_row["Predicted_Sales"].iloc[0])
        st.metric("Tổng doanh số dự đoán ngày này", f"${total_pred:,.0f}")
        is_promo = fc_row["Promo_SKUs"].iloc[0] > 0 if "Promo_SKUs" in fc_row.columns else False
        st.caption(f"📅 {ts_sel.strftime('%A, %d/%m/%Y')}"
                   + ("  🎯 Promotional day" if is_promo else ""))

sku_table = predict_sku_for_date(selected_date, sku_profile, forecasts)

if sku_table.empty:
    st.warning("Ngày đã chọn không nằm trong khoảng dự đoán.")
else:
    # ── Bộ lọc ────────────────────────────────────────────────────────────────
    filter_col1, filter_col2, filter_col3 = st.columns([2, 2, 1])
    with filter_col1:
        if "Style / Danh mục" in sku_table.columns:
            cats = ["— Tất cả —"] + sorted(sku_table["Style / Danh mục"].dropna().unique().tolist())
            sel_cat = st.selectbox("Lọc theo style / danh mục", cats)
            if sel_cat != "— Tất cả —":
                sku_table = sku_table[sku_table["Style / Danh mục"] == sel_cat]
    with filter_col2:
        if "Khu vực" in sku_table.columns:
            regions = ["— Tất cả —"] + sorted(sku_table["Khu vực"].dropna().unique().tolist())
            sel_region = st.selectbox("Lọc theo khu vực", regions)
            if sel_region != "— Tất cả —":
                sku_table = sku_table[sku_table["Khu vực"] == sel_region]
    with filter_col3:
        only_positive = st.checkbox("Chỉ hiện SKU > 0 units", value=True,
                                    help="Lọc ra các mã SKU có số lượng dự đoán lớn hơn 0")

    # Đếm trước khi lọc theo units (để báo cho user biết bao nhiêu mã bị ẩn)
    n_before_units_filter = len(sku_table)

    # Áp dụng filter Predicted Units > 0
    if only_positive and "Predicted Units" in sku_table.columns:
        sku_table = sku_table[sku_table["Predicted Units"] > 0]

    label = "Mã SKU" if using_sku_lvl else "Nhóm sản phẩm"
    n_zero_hidden = n_before_units_filter - len(sku_table)
    header_note = f"  —  {n_zero_hidden} mã dự đoán = 0 đã ẩn" if only_positive and n_zero_hidden > 0 else ""
    st.subheader(f"📋 Danh sách {label} – {selected_date.strftime('%d/%m/%Y')} ({len(sku_table):,} {label}){header_note}")
    st.dataframe(sku_table, use_container_width=True)

    def to_excel(df: pd.DataFrame, sel_date: date, t_pred: float) -> bytes:
        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="SKU Forecast", index=True)
            summary = pd.DataFrame({
                "Thông tin": ["Ngày dự đoán", "Tổng doanh số ($)", f"Số {label}", "Model version"],
                "Giá trị": [
                    sel_date.strftime("%d/%m/%Y"),
                    f"${t_pred:,.0f}",
                    len(df),
                    st.session_state.get("active_model_version", "N/A"),
                ]
            })
            summary.to_excel(writer, sheet_name="Summary", index=False)
            ws = writer.sheets["SKU Forecast"]
            for col_cells in ws.columns:
                max_len = max((len(str(c.value)) for c in col_cells if c.value), default=10)
                ws.column_dimensions[col_cells[0].column_letter].width = min(max_len + 4, 40)
        return output.getvalue()

    st.download_button(
        label="📥 Tải xuống Excel",
        data=to_excel(sku_table, selected_date, total_pred),
        file_name=f"SKU_forecast_{selected_date.strftime('%Y%m%d')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 – Biến động theo Style / Danh mục
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.header("📊 Biến động theo Style / Danh mục")

if category_col is None or category_col not in sku_profile.columns:
    st.info("Không tìm thấy cột style/danh mục trong dữ liệu.")
else:
    period_choice = st.radio(
        "Khoảng thời gian xem biến động",
        ["1 tuần tới", "1 tháng tới"],
        horizontal=True
    )
    days_ahead = 7 if period_choice == "1 tuần tới" else 30

    today = datetime.now().date()
    end_date = today + timedelta(days=days_ahead)
    fc_window = forecasts[
        (forecasts["Date"].dt.date >= today) &
        (forecasts["Date"].dt.date <= end_date)
    ].copy()
    if fc_window.empty:
        fc_window = forecasts.head(days_ahead).copy()

    # Tỷ trọng mỗi style/category từ dữ liệu lịch sử
    cat_share = (
        sku_profile.groupby(category_col)["_ref_sum"]
        .sum()
        .reset_index()
        .rename(columns={"_ref_sum": "_val"})
    )
    total_ref = cat_share["_val"].sum()
    cat_share["share"] = cat_share["_val"] / total_ref if total_ref > 0 else 1 / len(cat_share)

    # Phân bổ forecast theo style theo từng ngày
    rows = []
    for _, fc_r in fc_window.iterrows():
        for _, cr in cat_share.iterrows():
            rows.append({
                "Date": fc_r["Date"],
                "Style / Danh mục": cr[category_col],
                "Predicted Sales ($)": round(fc_r["Predicted_Sales"] * cr["share"], 2),
            })
    cat_fc_df = pd.DataFrame(rows)

    # Chart 1: Stacked area
    st.subheader(f"📈 Dự đoán doanh số theo style – {period_choice}")
    fig_area = px.area(
        cat_fc_df,
        x="Date", y="Predicted Sales ($)", color="Style / Danh mục",
        title=f"Biến động doanh số theo style ({period_choice})",
        labels={"Predicted Sales ($)": "Doanh số dự đoán ($)", "Date": "Ngày"},
    )
    fig_area.update_layout(height=450, hovermode="x unified", legend_title_text="Style")
    st.plotly_chart(fig_area, use_container_width=True)

    # Chart 2: Pie + Bar
    col_pie, col_bar = st.columns(2)
    with col_pie:
        st.subheader("🥧 Tỷ trọng style ngày đã chọn")
        day_cat = cat_fc_df[cat_fc_df["Date"] == pd.Timestamp(selected_date)]
        if not day_cat.empty:
            fig_pie = px.pie(
                day_cat, names="Style / Danh mục", values="Predicted Sales ($)",
                title=f"Tỷ trọng – {selected_date.strftime('%d/%m/%Y')}", hole=0.4,
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            fig_pie.update_layout(height=400)
            st.plotly_chart(fig_pie, use_container_width=True)

    with col_bar:
        st.subheader("📊 Tổng dự đoán theo style")
        cat_total = cat_fc_df.groupby("Style / Danh mục")["Predicted Sales ($)"].sum().reset_index()
        cat_total = cat_total.sort_values("Predicted Sales ($)", ascending=True)
        fig_bar = px.bar(
            cat_total, x="Predicted Sales ($)", y="Style / Danh mục", orientation="h",
            title=f"Tổng doanh số dự đoán – {period_choice}",
            color="Predicted Sales ($)", color_continuous_scale="Blues",
        )
        fig_bar.update_layout(height=400, coloraxis_showscale=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    # Chart 3: Top SKU trong style được chọn
    st.markdown("---")
    st.subheader("🔎 Mã SKU nổi bật trong từng style")

    all_cats = sorted(cat_share[category_col].dropna().unique().tolist())
    focus_cat = st.selectbox("Chọn style để xem chi tiết mã SKU", all_cats)

    cat_sku_data = sku_profile[sku_profile[category_col] == focus_cat].copy()
    if cat_sku_data.empty:
        st.info("Không có mã SKU nào trong style này.")
    else:
        total_window = fc_window["Predicted_Sales"].sum()
        cat_ws = float(cat_share.loc[cat_share[category_col] == focus_cat, "share"].iloc[0]) if focus_cat in cat_share[category_col].values else 0
        cat_total_window = total_window * cat_ws

        _cat_ref_total = cat_sku_data["_ref_sum"].sum()
        cat_sku_data["cat_share"] = cat_sku_data["_ref_sum"] / (_cat_ref_total if _cat_ref_total > 0 else 1)
        cat_sku_data["Predicted Sales ($)"] = (cat_sku_data["cat_share"] * cat_total_window).round(2)
        cat_sku_data = cat_sku_data.rename(columns={product_col: "Mã SKU"})
        cat_sku_data = cat_sku_data.sort_values("Predicted Sales ($)", ascending=False).head(20)

        fig_sku = px.bar(
            cat_sku_data,
            x="Predicted Sales ($)", y="Mã SKU", orientation="h",
            title=f"Top mã SKU – {focus_cat} ({period_choice})",
            color="Predicted Sales ($)", color_continuous_scale="Oranges",
        )
        fig_sku.update_layout(height=max(400, len(cat_sku_data) * 28), coloraxis_showscale=False)
        st.plotly_chart(fig_sku, use_container_width=True)

        # Bảng SKU chi tiết trong style
        show_cols_sku = [c for c in ["Mã SKU", "Predicted Sales ($)", "_units_sum", "_sales_sum"] if c in cat_sku_data.columns]
        st.dataframe(
            cat_sku_data[show_cols_sku].rename(columns={
                "_units_sum": "Units lịch sử", "_sales_sum": "Doanh số lịch sử ($)"
            }).reset_index(drop=True),
            use_container_width=True
        )

    # Export category view
    st.markdown("---")
    def cat_to_excel(cat_df: pd.DataFrame) -> bytes:
        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            cat_df.to_excel(writer, sheet_name="Style Forecast", index=False)
            try:
                pivot = cat_df.pivot_table(
                    index="Style / Danh mục",
                    columns=pd.to_datetime(cat_df["Date"]).dt.strftime("%d/%m"),
                    values="Predicted Sales ($)",
                    aggfunc="sum"
                )
                pivot.to_excel(writer, sheet_name="Pivot by Date")
            except Exception:
                pass
            for ws_name in writer.sheets:
                ws = writer.sheets[ws_name]
                for col_cells in ws.columns:
                    ml = max((len(str(c.value)) for c in col_cells if c.value), default=10)
                    ws.column_dimensions[col_cells[0].column_letter].width = min(ml + 4, 35)
        return output.getvalue()

    st.download_button(
        label=f"📥 Tải Excel biến động style ({period_choice})",
        data=cat_to_excel(cat_fc_df),
        file_name=f"style_forecast_{period_choice.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.subheader("📅 SKU Forecast Info")
st.sidebar.write(f"**Khoảng dự đoán:** {fc_min} → {fc_max}")
st.sidebar.write(f"**Tổng ngày:** {len(forecasts)}")
st.sidebar.write(f"**Model version:** {st.session_state.get('active_model_version', 'N/A')}")

if using_sku_lvl and product_col:
    n_sku = int(working_data[product_col].nunique())
    st.sidebar.success(f"✅ SKU thực: **{n_sku:,} mã**")
    if category_col:
        n_cat = int(working_data[category_col].nunique())
        st.sidebar.write(f"**Style/Danh mục:** {n_cat}")
else:
    n_grp = int(working_data[product_col].nunique()) if product_col else 0
    st.sidebar.warning(f"⚠️ Category groups: {n_grp} (chưa phân rã SKU)")
