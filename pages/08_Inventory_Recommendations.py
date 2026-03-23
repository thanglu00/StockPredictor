import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
from datetime import datetime
from utils.auth import require_login, require_role, audit
from utils.onboarding import require, show_progress_bar

st.set_page_config(page_title="Inventory Recommendations - WMS", page_icon="📦", layout="wide")
if not require_login(): st.stop()
if not require_role(["manager", "analyst"]): st.stop()

st.title("📦 Khuyến nghị tồn kho")
st.markdown("Phân tích rủi ro tồn kho và đề xuất hành động dựa trên dự báo nhu cầu.")

show_progress_bar()
if not require(["data", "model", "forecast"]): st.stop()

sales_data: pd.DataFrame = st.session_state.sales_data.copy()
forecasts: pd.DataFrame  = st.session_state.forecasts.copy()
forecasts["Date"] = pd.to_datetime(forecasts["Date"])

product_col  = next((c for c in ["Product", "product", "SKU", "sku", "Item"] if c in sales_data.columns), None)
category_col = next((c for c in ["Product Category", "Category", "product_category", "Retailer", "category"] if c in sales_data.columns), None)
sales_col    = next((c for c in ["Total Sales", "total_sales", "Sales", "Revenue", "revenue"] if c in sales_data.columns), None)
units_col    = next((c for c in ["Units Sold", "units_sold", "Units", "Quantity", "quantity"] if c in sales_data.columns), None)
price_col    = next((c for c in ["Price per Unit", "price_per_unit", "selling_price", "Unit Price"] if c in sales_data.columns), None)

if product_col is None:
    st.error("Không tìm thấy cột sản phẩm trong dữ liệu.")
    st.stop()

# ── Sidebar parameters ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("---")
    st.subheader("Tham số tồn kho")
    lead_time   = st.number_input("Lead time (ngày)", 1, 60, 7)
    service_lvl = st.slider("Mức dịch vụ mục tiêu (%)", 80, 99, 95) / 100
    horizon     = st.selectbox("Khoảng dự báo", ["7 ngày", "14 ngày", "30 ngày"], index=1)
    horizon_days = int(horizon.split()[0])
    current_stock_input = st.number_input(
        "Tồn kho trung bình hiện tại (units, áp dụng nếu chưa có dữ liệu)",
        min_value=0, value=500
    )

# ── Build SKU-level stats ─────────────────────────────────────────────────────
from scipy.stats import norm

grp_cols = [c for c in [product_col, category_col] if c is not None]

# Build agg dict only for columns that exist
agg_dict: dict = {}
if sales_col and sales_col in sales_data.columns:
    agg_dict[sales_col] = ["sum", "mean", "std"]
if units_col and units_col in sales_data.columns:
    agg_dict[units_col] = ["sum", "mean", "std"]
if price_col and price_col in sales_data.columns:
    agg_dict[price_col] = "mean"

if not agg_dict:
    st.error("Không tìm thấy cột số liệu (doanh số / số lượng) trong dữ liệu.")
    st.stop()

profile = sales_data.groupby(grp_cols).agg(agg_dict)
profile.columns = ["_".join(c) if isinstance(c, tuple) else c for c in profile.columns]
profile = profile.reset_index()

# Normalise column references
_s_sum  = f"{sales_col}_sum"  if sales_col else None
_s_mean = f"{sales_col}_mean" if sales_col else None
_u_mean = f"{units_col}_mean" if units_col else None
_u_std  = f"{units_col}_std"  if units_col else None

if _s_sum and _s_sum in profile.columns:
    total_ref = profile[_s_sum].sum()
    profile["sales_share"] = profile[_s_sum] / total_ref if total_ref > 0 else 1 / len(profile)
elif units_col and f"{units_col}_sum" in profile.columns:
    total_ref = profile[f"{units_col}_sum"].sum()
    profile["sales_share"] = profile[f"{units_col}_sum"] / total_ref if total_ref > 0 else 1 / len(profile)
else:
    profile["sales_share"] = 1 / len(profile)

# Forecast window
fc_window = forecasts.head(horizon_days)
total_fc   = fc_window["Predicted_Sales"].sum()

z = norm.ppf(service_lvl)

rows = []
for _, row in profile.iterrows():
    avg_daily_units = float(row[_u_mean]) if _u_mean and _u_mean in row.index else 1.0
    if np.isnan(avg_daily_units) or avg_daily_units <= 0:
        avg_daily_units = 1.0
    std_val = float(row[_u_std]) if _u_std and _u_std in row.index and not np.isnan(row[_u_std]) else avg_daily_units * 0.3
    std_daily_units = std_val if std_val > 0 else avg_daily_units * 0.3

    fc_demand  = row["sales_share"] * total_fc
    s_mean_val = float(row[_s_mean]) if _s_mean and _s_mean in row.index else 0
    avg_price  = (s_mean_val / avg_daily_units) if s_mean_val > 0 and avg_daily_units > 0 else 50.0
    avg_price  = max(avg_price, 1.0)
    fc_units   = fc_demand / avg_price
    safety_stock      = z * std_daily_units * np.sqrt(lead_time)
    reorder_point     = avg_daily_units * lead_time + safety_stock
    projected_stock   = current_stock_input * row["sales_share"] * len(profile)
    days_of_stock     = projected_stock / avg_daily_units if avg_daily_units > 0 else 999
    projected_end     = projected_stock - fc_units

    if days_of_stock < lead_time:
        risk = "🔴 Nguy hiểm"
        risk_key = "high"
        action = "Nhập hàng ngay"
    elif days_of_stock < lead_time * 1.5:
        risk = "🟡 Cảnh báo"
        risk_key = "medium"
        action = "Lên kế hoạch nhập hàng"
    elif projected_stock > fc_units * 3:
        risk = "🟠 Tồn dư"
        risk_key = "overstock"
        action = "Giảm nhập hàng"
    else:
        risk = "🟢 Ổn định"
        risk_key = "low"
        action = "Theo dõi định kỳ"

    reorder_qty = max(0, round(fc_units + safety_stock - projected_stock))

    r = {product_col: row[product_col]}
    if category_col and category_col in row:
        r[category_col] = row[category_col]
    r.update({
        "Nhu cầu dự báo (units)": round(fc_units),
        "Tồn kho dự kiến cuối kỳ": round(projected_end),
        "Ngày còn hàng ước tính": round(days_of_stock, 1),
        "Safety Stock": round(safety_stock),
        "Reorder Point": round(reorder_point),
        "Đề xuất nhập (units)": reorder_qty,
        "Mức độ rủi ro": risk,
        "_risk_key": risk_key,
        "Hành động": action,
    })
    rows.append(r)

rec_df = pd.DataFrame(rows)

# ── KPI cards ─────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
high  = (rec_df["_risk_key"] == "high").sum()
med   = (rec_df["_risk_key"] == "medium").sum()
over  = (rec_df["_risk_key"] == "overstock").sum()
ok    = (rec_df["_risk_key"] == "low").sum()

c1.metric("🔴 Nguy hiểm — hết hàng", high)
c2.metric("🟡 Cảnh báo — sắp thiếu", med)
c3.metric("🟠 Tồn dư", over)
c4.metric("🟢 Ổn định", ok)

st.markdown("---")

# ── Pie chart risk distribution ───────────────────────────────────────────────
col1, col2 = st.columns([1, 2])
with col1:
    st.subheader("Phân bố rủi ro tồn kho")
    pie_data = pd.DataFrame({
        "Mức độ": ["Nguy hiểm", "Cảnh báo", "Tồn dư", "Ổn định"],
        "Số SKU": [high, med, over, ok],
    })
    fig = px.pie(pie_data, names="Mức độ", values="Số SKU",
                 color_discrete_sequence=["#dc3545", "#ffc107", "#fd7e14", "#28a745"],
                 hole=0.4)
    fig.update_layout(height=320, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader(f"Top SKU cần nhập hàng ngay ({horizon})")
    urgent = rec_df[rec_df["_risk_key"].isin(["high", "medium"])].copy()
    urgent = urgent.sort_values("Đề xuất nhập (units)", ascending=False).head(15)
    if not urgent.empty:
        fig = px.bar(urgent, x="Đề xuất nhập (units)", y=product_col,
                     orientation="h", color="Mức độ rủi ro",
                     color_discrete_map={"🔴 Nguy hiểm": "#dc3545", "🟡 Cảnh báo": "#ffc107"},
                     title="SKU cần nhập hàng")
        fig.update_layout(height=320, margin=dict(t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("Không có SKU nào cần nhập hàng khẩn cấp trong kỳ này.")

st.markdown("---")

# ── Recommendation table ──────────────────────────────────────────────────────
st.subheader("📋 Bảng khuyến nghị chi tiết theo SKU")

filter_risk = st.multiselect(
    "Lọc theo mức độ rủi ro",
    options=rec_df["Mức độ rủi ro"].unique().tolist(),
    default=rec_df["Mức độ rủi ro"].unique().tolist(),
)
show_df = rec_df[rec_df["Mức độ rủi ro"].isin(filter_risk)].drop(columns=["_risk_key"])
show_df = show_df.rename(columns={product_col: "SKU / Sản phẩm",
                                   category_col: "Danh mục"} if category_col else {product_col: "SKU / Sản phẩm"})
st.dataframe(show_df, use_container_width=True, hide_index=True)

# ── Overstock warning ─────────────────────────────────────────────────────────
overstock = rec_df[rec_df["_risk_key"] == "overstock"]
if not overstock.empty:
    st.markdown("---")
    st.subheader("🟠 SKU tồn kho dư thừa — nhu cầu thấp")
    fig2 = px.bar(overstock.head(15), x=product_col, y="Tồn kho dự kiến cuối kỳ",
                  title="SKU có tồn kho dư sau kỳ dự báo",
                  color_discrete_sequence=["#fd7e14"])
    fig2.update_layout(height=350)
    st.plotly_chart(fig2, use_container_width=True)

# ── Export ────────────────────────────────────────────────────────────────────
st.markdown("---")
def to_excel(df: pd.DataFrame) -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="Khuyến nghị tồn kho", index=False)
        ws = w.sheets["Khuyến nghị tồn kho"]
        for col_cells in ws.columns:
            ws.column_dimensions[col_cells[0].column_letter].width = min(
                max(len(str(c.value or "")) for c in col_cells) + 4, 40)
    return buf.getvalue()

export_df = show_df.copy()
st.download_button("📥 Xuất Excel khuyến nghị",
                   data=to_excel(export_df),
                   file_name=f"inventory_recommendations_{datetime.now().strftime('%Y%m%d')}.xlsx",
                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
audit("EXPORT", f"Xuất khuyến nghị tồn kho ({horizon})")
