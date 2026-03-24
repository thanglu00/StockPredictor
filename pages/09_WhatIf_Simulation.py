import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
from utils.auth import require_login, require_role, audit
from utils.onboarding import require, show_progress_bar

st.set_page_config(page_title="What-If Simulation - WMS", page_icon="🔬", layout="wide")
if not require_login(): st.stop()
if not require_role(["manager", "analyst"]): st.stop()

st.title("🔬 Mô phỏng What-If")
st.markdown("Thay đổi các tham số để xem tác động đến tồn kho và nhu cầu trong tương lai.")

show_progress_bar()
if not require(["data", "model", "forecast"]): st.stop()

sales_data: pd.DataFrame = st.session_state.sales_data.copy()
forecasts: pd.DataFrame  = st.session_state.forecasts.copy()
forecasts["Date"] = pd.to_datetime(forecasts["Date"])

# ── Scenario controls ─────────────────────────────────────────────────────────
st.header("⚙️ Thiết lập kịch bản")

c1, c2, c3, c4 = st.columns(4)

with c1:
    demand_change = st.slider(
        "Thay đổi nhu cầu (%)",
        min_value=-50, max_value=100, value=0, step=5,
        help="Ví dụ: +20% nếu chạy chương trình khuyến mãi"
    )

with c2:
    lead_time_base = st.number_input("Lead time hiện tại (ngày)", 1, 60, 7)
    lead_time_new  = st.number_input("Lead time kịch bản (ngày)", 1, 60, 7, key="lt_new")

with c3:
    current_stock = st.number_input("Tồn kho ban đầu (units)", 0, 100000, 5000)
    inbound_plan  = st.number_input("Hàng dự kiến nhập thêm (units)", 0, 100000, 0)

with c4:
    horizon_days = st.selectbox("Khoảng thời gian mô phỏng", [7, 14, 30, 60], index=1)
    service_level = st.slider("Mức dịch vụ (%)", 80, 99, 95) / 100

scenario_name = st.text_input("Tên kịch bản", value=f"Kịch bản {datetime.now().strftime('%H:%M')}")

st.markdown("---")

# ── Build simulation ──────────────────────────────────────────────────────────
fc = forecasts.head(horizon_days).copy()
fc["Forecast_Base"] = fc["Predicted_Sales"]
fc["Forecast_Adjusted"] = fc["Predicted_Sales"] * (1 + demand_change / 100)

# Cumulative stock
from scipy.stats import norm
z = norm.ppf(service_level)

_units_col = next((c for c in ["Units Sold", "units_sold", "Units", "Quantity", "quantity"] if c in sales_data.columns), None)
_sales_col = next((c for c in ["Total Sales", "total_sales", "Sales", "Revenue", "revenue"] if c in sales_data.columns), None)
avg_daily_units_base = float(sales_data[_units_col].mean()) if _units_col else 100.0
_total_units = float(sales_data[_units_col].sum()) if _units_col else 0
_total_sales = float(sales_data[_sales_col].sum()) if _sales_col else 0
avg_price = (_total_sales / _total_units) if _total_units > 0 and _total_sales > 0 else 1.0

fc["Units_Base"]     = fc["Forecast_Base"] / avg_price
fc["Units_Adjusted"] = fc["Forecast_Adjusted"] / avg_price

stock_base = []
stock_adj  = []
s_base = current_stock
s_adj  = current_stock

for i, row in fc.iterrows():
    s_base = s_base - row["Units_Base"]
    s_adj  = s_adj  - row["Units_Adjusted"]
    if i == fc.index[len(fc) // 2]:  # add inbound at midpoint
        s_base += inbound_plan
        s_adj  += inbound_plan
    stock_base.append(max(s_base, 0))
    stock_adj.append(max(s_adj, 0))

fc["Stock_Base"]     = stock_base
fc["Stock_Adjusted"] = stock_adj
fc["Stockout_Base"]  = [s_base <= 0 for s_base in stock_base]
fc["Stockout_Adj"]   = [s_adj  <= 0 for s_adj  in stock_adj]

safety_stock_base = z * (avg_daily_units_base * 0.3) * np.sqrt(lead_time_base)
safety_stock_adj  = z * (avg_daily_units_base * 0.3) * np.sqrt(lead_time_new)

# ── KPI comparison ────────────────────────────────────────────────────────────
st.header("📊 So sánh kịch bản gốc vs kịch bản mô phỏng")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Tổng nhu cầu — Gốc",      f"{fc['Units_Base'].sum():,.0f} units")
k2.metric("Tổng nhu cầu — Kịch bản", f"{fc['Units_Adjusted'].sum():,.0f} units",
          delta=f"{fc['Units_Adjusted'].sum() - fc['Units_Base'].sum():+.0f}")
k3.metric("Ngày hết hàng — Gốc",      fc["Stockout_Base"].sum())
k4.metric("Ngày hết hàng — Kịch bản", fc["Stockout_Adj"].sum(),
          delta=int(fc["Stockout_Adj"].sum() - fc["Stockout_Base"].sum()))

st.markdown("---")

# ── Chart 1: Demand comparison ────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fc["Date"], y=fc["Forecast_Base"],
                             name="Dự báo gốc", line=dict(color="steelblue", width=2)))
    fig.add_trace(go.Scatter(x=fc["Date"], y=fc["Forecast_Adjusted"],
                             name=f"Kịch bản ({demand_change:+d}%)",
                             line=dict(color="darkorange", width=2, dash="dash")))
    fig.update_layout(title="Nhu cầu dự báo: Gốc vs Kịch bản",
                      xaxis_title="Ngày", yaxis_title="Doanh số ($)", height=380)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    # Chart 2: Projected stock
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=fc["Date"], y=fc["Stock_Base"],
                              name="Tồn kho — Gốc", fill="tozeroy",
                              line=dict(color="steelblue"), fillcolor="rgba(70,130,180,0.15)"))
    fig2.add_trace(go.Scatter(x=fc["Date"], y=fc["Stock_Adjusted"],
                              name="Tồn kho — Kịch bản", fill="tozeroy",
                              line=dict(color="darkorange", dash="dash"),
                              fillcolor="rgba(255,140,0,0.10)"))
    fig2.add_hline(y=safety_stock_base, line_dash="dot", line_color="green",
                   annotation_text=f"Safety stock gốc ({safety_stock_base:.0f})")
    fig2.add_hline(y=safety_stock_adj, line_dash="dot", line_color="red",
                   annotation_text=f"Safety stock kịch bản ({safety_stock_adj:.0f})")
    fig2.add_hline(y=0, line_color="red", line_width=1)
    fig2.update_layout(title="Tồn kho dự kiến theo thời gian",
                       xaxis_title="Ngày", yaxis_title="Tồn kho (units)", height=380)
    st.plotly_chart(fig2, use_container_width=True)

# ── Stockout risk table ───────────────────────────────────────────────────────
stockout_adj = fc[fc["Stockout_Adj"]]
if not stockout_adj.empty:
    st.warning(f"⚠️ Kịch bản này có **{len(stockout_adj)} ngày** có nguy cơ hết hàng!")
    st.dataframe(
        stockout_adj[["Date", "Units_Adjusted", "Stock_Adjusted"]]
        .rename(columns={"Date": "Ngày", "Units_Adjusted": "Nhu cầu (units)",
                         "Stock_Adjusted": "Tồn kho dự kiến"}),
        use_container_width=True, hide_index=True
    )
else:
    st.success("✅ Kịch bản này không có nguy cơ hết hàng trong khoảng thời gian mô phỏng.")

st.markdown("---")

# ── Recommendations from simulation ──────────────────────────────────────────
st.subheader("💡 Khuyến nghị từ mô phỏng")

min_stock_adj = min(stock_adj)
reorder_needed = max(0, safety_stock_adj - min_stock_adj + fc["Units_Adjusted"].sum())

recs = []
if demand_change > 0:
    recs.append(f"📈 Nhu cầu tăng **{demand_change}%** — cần chuẩn bị thêm **{reorder_needed:,.0f} units** để đáp ứng.")
if lead_time_new > lead_time_base:
    recs.append(f"⏳ Lead time tăng từ {lead_time_base} → {lead_time_new} ngày — safety stock cần tăng từ **{safety_stock_base:.0f}** lên **{safety_stock_adj:.0f} units**.")
if fc["Stockout_Adj"].sum() > 0:
    recs.append(f"🚨 Có **{fc['Stockout_Adj'].sum()} ngày** hết hàng dự kiến — cần nhập thêm hàng hoặc rút ngắn lead time.")
if min_stock_adj > fc["Units_Adjusted"].sum() * 0.5:
    recs.append("✅ Tồn kho dự kiến cuối kỳ còn nhiều — có thể giảm đơn hàng nhập hoặc đẩy mạnh tiêu thụ.")
if not recs:
    recs.append("✅ Kịch bản ổn định — không có vấn đề đáng lo ngại trong khoảng thời gian mô phỏng.")

for rec in recs:
    st.info(rec)

audit("WHATIF", f"Kịch bản: '{scenario_name}' | demand={demand_change:+d}% | LT={lead_time_new}d | stock={current_stock}")
