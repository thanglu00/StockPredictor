import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta, date
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Demand Predictions - WMS",
    page_icon="🔮",
    layout="wide"
)

from utils.auth import require_login, require_role
if not require_login(): st.stop()
if not require_role(["manager", "analyst", "viewer", "admin"]): st.stop()

st.title("🔮 Phân tích Demand Spike & Sự kiện Khuyến mãi")
st.markdown("Phân tích đỉnh nhu cầu từ dữ liệu lịch sử, lịch sự kiện khuyến mãi và khuyến nghị tồn kho.")

from utils.onboarding import require, show_progress_bar
show_progress_bar()
if not require(["data", "model", "forecast"]):
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Dữ liệu
# ─────────────────────────────────────────────────────────────────────────────
forecasts  = st.session_state.forecasts.copy()
sales_data = st.session_state.sales_data.copy()
forecasts["Date"] = pd.to_datetime(forecasts["Date"])

_sku_lvl = st.session_state.get("sku_level_data")
if _sku_lvl is not None and isinstance(_sku_lvl, pd.DataFrame) and len(_sku_lvl) > 0:
    hist_df       = _sku_lvl.copy()
    using_sku_lvl = True
else:
    hist_df       = sales_data.copy()
    using_sku_lvl = False

# Chuẩn hóa tên cột
date_col    = next((c for c in ["date", "invoice_date", "Invoice Date", "Date"] if c in hist_df.columns), None)
units_col   = next((c for c in ["units_sold", "Units Sold", "units", "Units"] if c in hist_df.columns), None)
sales_col   = next((c for c in ["total_sales", "Total Sales", "sales", "Revenue"] if c in hist_df.columns), None)
promo_col   = "is_promotional" if "is_promotional" in hist_df.columns else None
event_col   = "event_name"     if "event_name"     in hist_df.columns else None
cat_col     = next((c for c in ["category_group", "Product", "product"] if c in hist_df.columns), None)
sku_col     = next((c for c in ["sku_id", "sku"] if c in hist_df.columns), None)

if date_col:
    hist_df[date_col] = pd.to_datetime(hist_df[date_col], errors='coerce')
    hist_df = hist_df.dropna(subset=[date_col])
if units_col:
    hist_df[units_col] = pd.to_numeric(hist_df[units_col], errors='coerce').fillna(0)
if sales_col:
    hist_df[sales_col] = pd.to_numeric(hist_df[sales_col], errors='coerce').fillna(0)

# ─────────────────────────────────────────────────────────────────────────────
# Lịch sự kiện khuyến mãi (giống hệt notebook_01)
# ─────────────────────────────────────────────────────────────────────────────
PROMO_EVENTS = [
    {"name": "New Year Sale",    "month_start": 1,  "day_start": 1,  "month_end": 1,  "day_end": 5,  "color": "#e74c3c"},
    {"name": "Spring Sale",      "month_start": 3,  "day_start": 15, "month_end": 3,  "day_end": 21, "color": "#e67e22"},
    {"name": "Back to School",   "month_start": 8,  "day_start": 1,  "month_end": 8,  "day_end": 15, "color": "#f39c12"},
    {"name": "Black Friday",     "month_start": 11, "day_start": 25, "month_end": 11, "day_end": 28, "color": "#8e44ad"},
    {"name": "Holiday Sale",     "month_start": 12, "day_start": 20, "month_end": 12, "day_end": 26, "color": "#2980b9"},
]

def get_event_for_date(dt):
    """Trả về tên event nếu ngày đó nằm trong lịch khuyến mãi."""
    for ev in PROMO_EVENTS:
        try:
            start = datetime(dt.year, ev["month_start"], ev["day_start"])
            end   = datetime(dt.year, ev["month_end"],   ev["day_end"])
            if start <= dt <= end:
                return ev["name"]
        except Exception:
            pass
    return "Regular"

def is_promo_date(dt):
    return get_event_for_date(dt) != "Regular"

def upcoming_events(n_days=365):
    """Danh sách event sắp tới trong n_days ngày tới."""
    today = datetime.now().date()
    events = []
    for year in [today.year, today.year + 1]:
        for ev in PROMO_EVENTS:
            try:
                start = date(year, ev["month_start"], ev["day_start"])
                end   = date(year, ev["month_end"],   ev["day_end"])
                days_until = (start - today).days
                if 0 <= days_until <= n_days:
                    events.append({**ev, "start": start, "end": end,
                                   "days_until": days_until,
                                   "duration": (end - start).days + 1})
            except Exception:
                pass
    return sorted(events, key=lambda x: x["days_until"])

# ─────────────────────────────────────────────────────────────────────────────
# Aggregate lịch sử theo ngày
# ─────────────────────────────────────────────────────────────────────────────
daily_hist = None
if date_col and units_col:
    agg_dict = {units_col: 'sum'}
    if sales_col:
        agg_dict[sales_col] = 'sum'
    if promo_col and promo_col in hist_df.columns:
        agg_dict[promo_col] = 'max'
    if event_col and event_col in hist_df.columns:
        agg_dict[event_col] = 'first'

    daily_hist = hist_df.groupby(date_col).agg(agg_dict).reset_index()
    daily_hist = daily_hist.rename(columns={date_col: "date"})
    daily_hist = daily_hist.sort_values("date").reset_index(drop=True)

    # Nếu chưa có is_promotional, tạo từ lịch event
    if promo_col not in daily_hist.columns:
        daily_hist["is_promotional"] = daily_hist["date"].apply(
            lambda d: 1 if is_promo_date(d) else 0
        )
        daily_hist["event_name"] = daily_hist["date"].apply(get_event_for_date)
    else:
        if "event_name" not in daily_hist.columns:
            daily_hist["event_name"] = daily_hist["date"].apply(get_event_for_date)

    # Rolling statistics (phương pháp notebook_02)
    daily_hist["rolling_mean_7"]  = daily_hist[units_col].rolling(7, center=True, min_periods=1).mean()
    daily_hist["rolling_std_7"]   = daily_hist[units_col].rolling(7, center=True, min_periods=1).std().fillna(0)
    daily_hist["spike_threshold"] = daily_hist["rolling_mean_7"] + 1.5 * daily_hist["rolling_std_7"]
    daily_hist["is_spike_stat"]   = (daily_hist[units_col] > daily_hist["spike_threshold"]).astype(int)

# ─────────────────────────────────────────────────────────────────────────────
# Uplift statistics từ lịch sử
# ─────────────────────────────────────────────────────────────────────────────
uplift_by_event = {}
global_uplift   = 1.0
if daily_hist is not None and units_col in daily_hist.columns:
    nonpromo_avg = daily_hist.loc[daily_hist["is_promotional"] == 0, units_col].mean()
    nonpromo_avg = nonpromo_avg if pd.notna(nonpromo_avg) and nonpromo_avg > 0 else 1.0

    event_stats = (
        daily_hist[daily_hist["is_promotional"] == 1]
        .groupby("event_name")[units_col]
        .agg(["mean", "sum", "count"])
        .reset_index()
    )
    for _, row in event_stats.iterrows():
        uplift_by_event[row["event_name"]] = {
            "avg_units": row["mean"],
            "uplift":    row["mean"] / nonpromo_avg,
            "n_days":    int(row["count"]),
        }
    promo_avg   = daily_hist.loc[daily_hist["is_promotional"] == 1, units_col].mean()
    global_uplift = (promo_avg / nonpromo_avg) if pd.notna(promo_avg) and nonpromo_avg > 0 else 1.0

# ─────────────────────────────────────────────────────────────────────────────
# KPI ROW
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
kpi1, kpi2, kpi3, kpi4 = st.columns(4)

promo_days_hist = 0
stat_spike_days = 0
if daily_hist is not None:
    promo_days_hist = int(daily_hist["is_promotional"].sum())
    stat_spike_days = int(daily_hist["is_spike_stat"].sum())

next_events = upcoming_events(365)
next_event_name  = next_events[0]["name"]  if next_events else "—"
next_event_days  = next_events[0]["days_until"] if next_events else 0

with kpi1:
    st.metric("Ngày khuyến mãi (lịch sử)", f"{promo_days_hist:,}")
with kpi2:
    st.metric("Uplift trung bình (promo vs regular)",
              f"×{global_uplift:.2f}" if global_uplift > 0 else "—")
with kpi3:
    st.metric("Sự kiện sắp tới", next_event_name)
with kpi4:
    st.metric("Còn lại", f"{next_event_days} ngày" if next_events else "—")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 – Historical spike timeline
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.header("📈 Lịch sử bán hàng & Phát hiện Spike")

if daily_hist is None or units_col not in daily_hist.columns:
    st.warning("Không có dữ liệu lịch sử theo ngày. Upload dữ liệu và chạy phân rã SKU trước.")
else:
    fig_hist = go.Figure()

    # Non-promo days
    non_promo_mask = daily_hist["is_promotional"] == 0
    fig_hist.add_trace(go.Scatter(
        x=daily_hist.loc[non_promo_mask, "date"],
        y=daily_hist.loc[non_promo_mask, units_col],
        mode="lines",
        name="Regular",
        line=dict(color="#2980b9", width=1.5),
    ))

    # Promo days
    promo_mask = daily_hist["is_promotional"] == 1
    if promo_mask.any():
        fig_hist.add_trace(go.Scatter(
            x=daily_hist.loc[promo_mask, "date"],
            y=daily_hist.loc[promo_mask, units_col],
            mode="markers",
            name="Promo Day",
            marker=dict(color="#e74c3c", size=7, symbol="triangle-up"),
            text=daily_hist.loc[promo_mask, "event_name"],
            hovertemplate="<b>%{text}</b><br>Ngày: %{x|%d/%m/%Y}<br>Units: %{y:,.0f}<extra></extra>",
        ))

    # Rolling mean & threshold
    fig_hist.add_trace(go.Scatter(
        x=daily_hist["date"],
        y=daily_hist["rolling_mean_7"],
        mode="lines",
        name="Rolling Mean 7d",
        line=dict(color="#27ae60", width=1.5, dash="dot"),
    ))
    fig_hist.add_trace(go.Scatter(
        x=daily_hist["date"],
        y=daily_hist["spike_threshold"],
        mode="lines",
        name="Spike Threshold (mean + 1.5σ)",
        line=dict(color="#e67e22", width=1, dash="dash"),
        fill="tonexty",
        fillcolor="rgba(230,126,34,0.07)",
    ))

    # Statistical spike markers (not already caught by promo)
    stat_only = daily_hist[(daily_hist["is_spike_stat"] == 1) & (daily_hist["is_promotional"] == 0)]
    if len(stat_only) > 0:
        fig_hist.add_trace(go.Scatter(
            x=stat_only["date"],
            y=stat_only[units_col],
            mode="markers",
            name="Statistical Spike",
            marker=dict(color="#f39c12", size=8, symbol="diamond"),
        ))

    fig_hist.update_layout(
        title="Nhu cầu lịch sử — Ngày khuyến mãi & Statistical Spike",
        xaxis_title="Ngày",
        yaxis_title="Units bán",
        height=420,
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    col_stat1, col_stat2, col_stat3 = st.columns(3)
    with col_stat1:
        st.caption(f"🔴 Ngày promo: **{promo_days_hist}** ngày")
    with col_stat2:
        st.caption(f"🟠 Statistical spike (non-promo): **{len(stat_only)}** ngày")
    with col_stat3:
        nonpromo_avg_display = daily_hist.loc[non_promo_mask, units_col].mean()
        promo_avg_display    = daily_hist.loc[promo_mask, units_col].mean() if promo_mask.any() else 0
        st.caption(f"📊 Avg: Regular **{nonpromo_avg_display:,.0f}** | Promo **{promo_avg_display:,.0f}** units/day")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 – Uplift theo từng sự kiện
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.header("🎉 Phân tích Uplift theo Sự kiện Khuyến mãi")

if uplift_by_event:
    event_rows = []
    for evt_name, stats in uplift_by_event.items():
        base_name = evt_name.split(" 20")[0] if " 20" in evt_name else evt_name
        event_rows.append({
            "Sự kiện":       base_name,
            "Tên đầy đủ":   evt_name,
            "Avg units/ngày": round(stats["avg_units"], 1),
            "Uplift ratio":   round(stats["uplift"], 2),
            "Số ngày dữ liệu": stats["n_days"],
        })
    event_df = (
        pd.DataFrame(event_rows)
        .groupby("Sự kiện")
        .agg({"Avg units/ngày": "mean", "Uplift ratio": "mean", "Số ngày dữ liệu": "sum"})
        .round(2)
        .reset_index()
        .sort_values("Uplift ratio", ascending=False)
    )

    col_tbl, col_bar = st.columns([1, 1])
    with col_tbl:
        st.subheader("📋 Bảng uplift theo event")
        display_df = event_df.copy()
        display_df["Uplift ratio"] = display_df["Uplift ratio"].apply(lambda x: f"×{x:.2f}")
        display_df["Avg units/ngày"] = display_df["Avg units/ngày"].apply(lambda x: f"{x:,.1f}")
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    with col_bar:
        st.subheader("📊 So sánh uplift")
        fig_up = px.bar(
            event_df,
            x="Sự kiện", y="Uplift ratio",
            color="Uplift ratio",
            color_continuous_scale="Reds",
            labels={"Uplift ratio": "Uplift (×)"},
            text=event_df["Uplift ratio"].apply(lambda x: f"×{x:.2f}"),
        )
        fig_up.add_hline(y=1.0, line_dash="dash", line_color="grey",
                         annotation_text="Baseline (no uplift)")
        fig_up.update_layout(height=350, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_up, use_container_width=True)
else:
    st.info("Chưa có đủ dữ liệu ngày khuyến mãi để tính uplift. Đảm bảo dữ liệu có cột `is_promotional` hoặc `event_name`.")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 – 30-day forecast với promo calendar
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.header("🔭 Dự báo 30 ngày & Sự kiện trong kỳ")

forecasts["is_promo_fc"] = forecasts["Date"].apply(lambda d: 1 if is_promo_date(d) else 0)
forecasts["event_fc"]    = forecasts["Date"].apply(lambda d: get_event_for_date(d))

# Nếu có Promo_SKUs từ forecast_future, dùng kết hợp
if "Promo_SKUs" in forecasts.columns:
    forecasts["is_promo_fc"] = np.where(
        (forecasts["is_promo_fc"] == 1) | (forecasts["Promo_SKUs"] > 0), 1, 0
    )

promo_fc_days = int(forecasts["is_promo_fc"].sum())

fig_fc = go.Figure()

regular_fc = forecasts[forecasts["is_promo_fc"] == 0]
promo_fc   = forecasts[forecasts["is_promo_fc"] == 1]

fig_fc.add_trace(go.Bar(
    x=regular_fc["Date"], y=regular_fc["Predicted_Sales"],
    name="Regular", marker_color="#2980b9",
))
if len(promo_fc) > 0:
    fig_fc.add_trace(go.Bar(
        x=promo_fc["Date"], y=promo_fc["Predicted_Sales"],
        name="Promotional",
        marker_color="#e74c3c",
        text=promo_fc["event_fc"],
        textposition="outside",
    ))

fig_fc.update_layout(
    title="Dự báo doanh số 30 ngày — Phân loại theo sự kiện khuyến mãi",
    xaxis_title="Ngày",
    yaxis_title="Predicted Sales ($)",
    barmode="overlay",
    height=400,
    hovermode="x unified",
)
st.plotly_chart(fig_fc, use_container_width=True)

if promo_fc_days == 0:
    st.info(
        "ℹ️ Không có sự kiện khuyến mãi nào trong cửa sổ dự báo hiện tại. "
        "Xem lịch sự kiện sắp tới bên dưới để chuẩn bị trước."
    )
else:
    st.success(f"✅ Phát hiện **{promo_fc_days}** ngày khuyến mãi trong cửa sổ 30 ngày tới.")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 – Lịch sự kiện sắp tới & khuyến nghị tồn kho
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.header("📅 Lịch Sự kiện Khuyến mãi Sắp tới & Khuyến nghị Tồn kho")

next_12m = upcoming_events(365)

if not next_12m:
    st.info("Không có sự kiện khuyến mãi nào trong 12 tháng tới.")
else:
    for ev in next_12m:
        ev_name     = ev["name"]
        ev_start    = ev["start"]
        ev_end      = ev["end"]
        ev_days     = ev["days_until"]
        ev_duration = ev["duration"]
        ev_color    = ev.get("color", "#e74c3c")

        # Tìm uplift ratio cho event này
        base_key = ev_name  # event_name trong uplift_by_event có thể dạng "Black Friday 2021"
        matched_uplift = global_uplift
        for k, v in uplift_by_event.items():
            if ev_name in k or k.startswith(ev_name):
                matched_uplift = v["uplift"]
                break

        if ev_days <= 14:
            urgency_icon  = "🔴"
            urgency_label = "KHẨN CẤP"
            action_fn     = st.error
        elif ev_days <= 30:
            urgency_icon  = "🟡"
            urgency_label = "CẦN CHUẨN BỊ"
            action_fn     = st.warning
        else:
            urgency_icon  = "🟢"
            urgency_label = "LÊN KẾ HOẠCH"
            action_fn     = st.info

        stock_pct = max(int((matched_uplift - 1) * 100), 10)

        action_fn(
            f"{urgency_icon} **{ev_name}** &nbsp;|&nbsp; "
            f"{ev_start.strftime('%d/%m/%Y')} → {ev_end.strftime('%d/%m/%Y')} "
            f"({ev_duration} ngày) &nbsp;|&nbsp; "
            f"Còn **{ev_days} ngày** &nbsp;|&nbsp; "
            f"Uplift lịch sử: ×{matched_uplift:.2f} &nbsp;|&nbsp; "
            f"**{urgency_label}: Tăng tồn kho +{stock_pct}%**"
        )

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 – SKU / Category spike contributors
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.header("📦 SKU / Category bị ảnh hưởng nhất bởi Promo")

group_col = sku_col if using_sku_lvl and sku_col else cat_col

if daily_hist is not None and group_col and group_col in hist_df.columns and units_col and promo_col in hist_df.columns:
    try:
        grp = (
            hist_df.groupby([group_col, promo_col])[units_col]
            .mean()
            .reset_index()
        )
        pivot = grp.pivot(index=group_col, columns=promo_col, values=units_col).fillna(0)
        pivot.columns = [f"avg_units_{int(c)}" for c in pivot.columns]

        if "avg_units_1" in pivot.columns and "avg_units_0" in pivot.columns:
            pivot["uplift_ratio"] = pivot["avg_units_1"] / pivot["avg_units_0"].replace(0, np.nan)
            pivot["uplift_ratio"] = pivot["uplift_ratio"].fillna(0)
            pivot = pivot.sort_values("uplift_ratio", ascending=False).reset_index()

            col_top, col_chart = st.columns([1, 1])
            with col_top:
                top10 = pivot.head(10).copy()
                top10["Uplift"] = top10["uplift_ratio"].apply(lambda x: f"×{x:.2f}" if x > 0 else "—")
                top10["Avg Regular"] = top10["avg_units_0"].apply(lambda x: f"{x:,.2f}")
                top10["Avg Promo"]   = top10["avg_units_1"].apply(lambda x: f"{x:,.2f}")
                lbl = "SKU" if using_sku_lvl else "Category"
                top10 = top10.rename(columns={group_col: lbl})
                st.subheader(f"Top 10 {lbl} — Uplift cao nhất")
                st.dataframe(top10[[lbl, "Avg Regular", "Avg Promo", "Uplift"]],
                             use_container_width=True, hide_index=True)

            with col_chart:
                top5 = pivot.head(5)
                fig_sku = go.Figure()
                fig_sku.add_trace(go.Bar(
                    name="Regular", x=top5[group_col].astype(str),
                    y=top5["avg_units_0"], marker_color="#2980b9",
                ))
                fig_sku.add_trace(go.Bar(
                    name="Promo", x=top5[group_col].astype(str),
                    y=top5["avg_units_1"], marker_color="#e74c3c",
                ))
                fig_sku.update_layout(
                    barmode="group",
                    title=f"Top 5 {lbl} — Regular vs Promo avg units/day",
                    height=370,
                    xaxis=dict(tickangle=-30),
                )
                st.plotly_chart(fig_sku, use_container_width=True)
        else:
            st.info("Cần cả bản ghi promo lẫn non-promo để so sánh.")
    except Exception as e:
        st.error(f"Lỗi phân tích SKU: {e}")
else:
    st.info("Cần `sku_level_data` với cột `is_promotional` để phân tích này.")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 – Safety Stock Calculator
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.header("🎯 Tính Safety Stock & Reorder Point")

col_ss, col_rep = st.columns(2)

with col_ss:
    st.subheader("📊 Safety Stock Calculator")
    service_level  = st.slider("Mức dịch vụ mục tiêu (%)", 90, 99, 95) / 100
    lead_time_days = st.number_input("Lead time (ngày)", 1, 30, 7)

    if group_col and units_col and group_col in hist_df.columns:
        try:
            from scipy.stats import norm
            z_score = norm.ppf(service_level)

            if date_col and date_col in hist_df.columns:
                grp_daily = (
                    hist_df.groupby([group_col, date_col])[units_col]
                    .sum().reset_index()
                )
                demand_stats = (
                    grp_daily.groupby(group_col)[units_col]
                    .agg(["mean", "std"]).reset_index()
                )
            else:
                demand_stats = (
                    hist_df.groupby(group_col)[units_col]
                    .agg(["mean", "std"]).reset_index()
                )

            demand_stats = demand_stats.dropna(subset=["mean"])
            demand_stats["std"] = demand_stats["std"].fillna(demand_stats["mean"] * 0.3)
            demand_stats["Safety_Stock"]  = (z_score * demand_stats["std"] * np.sqrt(lead_time_days)).round(1)
            demand_stats["Reorder_Point"] = (demand_stats["mean"] * lead_time_days + demand_stats["Safety_Stock"]).round(1)

            top10_ss = demand_stats.nlargest(10, "mean").copy()
            lbl = "Mã SKU" if using_sku_lvl else "Nhóm"
            top10_ss = top10_ss.rename(columns={group_col: lbl, "mean": "Avg daily demand", "std": "Std Dev"})
            top10_ss["Avg daily demand"] = top10_ss["Avg daily demand"].round(2)
            top10_ss["Std Dev"]          = top10_ss["Std Dev"].round(2)
            st.dataframe(top10_ss[[lbl, "Avg daily demand", "Safety_Stock", "Reorder_Point"]],
                         use_container_width=True, hide_index=True)
        except Exception as e:
            st.error(f"Lỗi tính safety stock: {e}")
    else:
        st.info("Cần cột sản phẩm và units_sold.")

with col_rep:
    st.subheader("🔄 Lịch Replenishment (14 ngày)")
    avg_fc = forecasts["Predicted_Sales"].mean()
    today_ts = pd.Timestamp(datetime.now().date())

    for i in range(0, min(len(forecasts), 14), 2):
        row_fc       = forecasts.iloc[i]
        fc_date      = pd.Timestamp(row_fc["Date"])
        pred_sales   = row_fc["Predicted_Sales"]
        is_promo_day = row_fc["is_promo_fc"] == 1
        days_ahead   = (fc_date - today_ts).days

        if days_ahead < 0:
            continue

        ev_label = f" ({row_fc['event_fc']})" if is_promo_day else ""

        if is_promo_day:
            st.error(f"**{fc_date.strftime('%d/%m')}**{ev_label} — 🔴 Tăng tồn kho +{max(int((global_uplift - 1)*100), 20)}%")
        elif pred_sales > avg_fc * 1.15:
            st.warning(f"**{fc_date.strftime('%d/%m')}** — 🟡 Bổ sung thêm +20%")
        else:
            st.success(f"**{fc_date.strftime('%d/%m')}** — 🟢 Bổ sung tiêu chuẩn")

# ─────────────────────────────────────────────────────────────────────────────
# Export
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.header("📄 Xuất báo cáo")

col_e1, col_e2 = st.columns(2)
with col_e1:
    export_fc = forecasts[["Date", "Predicted_Units", "Predicted_Sales",
                            "is_promo_fc", "event_fc"]].copy()
    export_fc["is_promo_fc"] = export_fc["is_promo_fc"].map({0: "Regular", 1: "Promotional"})
    export_fc.columns = ["Ngày", "Predicted Units", "Predicted Sales ($)", "Loại ngày", "Sự kiện"]
    csv_fc = export_fc.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Tải dự báo có phân loại promo",
        data=csv_fc,
        file_name=f"forecast_promo_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )

with col_e2:
    if next_12m:
        event_export = []
        for ev in next_12m:
            base_uplift = global_uplift
            for k, v in uplift_by_event.items():
                if ev["name"] in k:
                    base_uplift = v["uplift"]
                    break
            event_export.append({
                "Sự kiện": ev["name"],
                "Bắt đầu": ev["start"].strftime("%Y-%m-%d"),
                "Kết thúc": ev["end"].strftime("%Y-%m-%d"),
                "Còn lại (ngày)": ev["days_until"],
                "Thời gian (ngày)": ev["duration"],
                "Uplift lịch sử (×)": round(base_uplift, 2),
                "Tăng tồn kho khuyến nghị (%)": max(int((base_uplift - 1) * 100), 10),
            })
        csv_ev = pd.DataFrame(event_export).to_csv(index=False).encode("utf-8")
        st.download_button(
            "📅 Tải lịch sự kiện & khuyến nghị",
            data=csv_ev,
            file_name=f"promo_calendar_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )
