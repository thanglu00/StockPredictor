import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
from datetime import datetime
from utils.auth import require_login, require_role, current_user, audit
from utils.onboarding import show_progress_bar
from utils import model_registry

st.set_page_config(page_title="Reports - WMS", page_icon="📄", layout="wide")
if not require_login(): st.stop()
if not require_role(["manager", "analyst", "admin"]): st.stop()

st.title("📄 Báo cáo tổng hợp")
st.markdown("Tổng hợp tình trạng hệ thống, hiệu suất model và khuyến nghị tồn kho.")

show_progress_bar()

user = current_user()
now  = datetime.now()

# ── Section helpers ───────────────────────────────────────────────────────────
def section(title: str) -> str:
    return f"\n{'='*60}\n{title}\n{'='*60}\n"


def kv(label: str, value) -> str:
    return f"  {label:<35} {value}\n"


# ── Build report data ─────────────────────────────────────────────────────────
report_lines = []
report_lines.append("WAREHOUSE MANAGEMENT SYSTEM — BÁO CÁO TỔNG HỢP")
report_lines.append(f"Tạo bởi: {user.get('name', 'N/A')} ({user.get('role', '')})")
report_lines.append(f"Thời gian: {now.strftime('%d/%m/%Y %H:%M:%S')}")

# ── 1. System overview ─────────────────────────────────────────────────────────
st.header("1. Tổng quan hệ thống")
has_data     = st.session_state.get("sales_data") is not None
has_model    = st.session_state.get("ml_model") is not None
has_forecast = st.session_state.get("forecasts") is not None
models       = model_registry.list_models()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Dữ liệu bán hàng", "✅ Đã tải" if has_data else "❌ Chưa tải")
c2.metric("Model ML", "✅ Sẵn sàng" if has_model else "❌ Chưa train")
c3.metric("Dự báo", "✅ Có" if has_forecast else "❌ Chưa tạo")
c4.metric("Tổng model đã lưu", len(models))

report_lines.append(section("1. TỔNG QUAN HỆ THỐNG"))
report_lines.append(kv("Dữ liệu bán hàng", "Đã tải" if has_data else "Chưa tải"))
report_lines.append(kv("Model ML", "Sẵn sàng" if has_model else "Chưa train"))
report_lines.append(kv("Dự báo", "Có" if has_forecast else "Chưa tạo"))
report_lines.append(kv("Tổng model đã lưu", len(models)))

# ── 2. Dataset summary ────────────────────────────────────────────────────────
st.markdown("---")
st.header("2. Tóm tắt dữ liệu")

if has_data:
    df = st.session_state.sales_data
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Số dòng", f"{len(df):,}")
    c2.metric("Số cột", df.shape[1])
    _sales_col = next((c for c in ["Total Sales", "total_sales", "Sales", "Revenue", "revenue"] if c in df.columns), None)
    _prod_col  = next((c for c in ["Product", "product", "SKU", "sku", "Item"] if c in df.columns), None)
    _date_col  = next((c for c in ["Invoice Date", "invoice_date", "Date", "date", "Order Date"] if c in df.columns), None)
    total_sales = df[_sales_col].sum() if _sales_col else 0
    c3.metric("Tổng doanh số", f"${total_sales:,.0f}")
    n_sku = df[_prod_col].nunique() if _prod_col else 0
    c4.metric("Số SKU", n_sku)

    if _date_col:
        d_min = pd.to_datetime(df[_date_col]).min().strftime("%d/%m/%Y")
        d_max = pd.to_datetime(df[_date_col]).max().strftime("%d/%m/%Y")
        st.caption(f"Khoảng thời gian dữ liệu: **{d_min}** → **{d_max}**")

    report_lines.append(section("2. DỮ LIỆU"))
    report_lines.append(kv("Số dòng", f"{len(df):,}"))
    report_lines.append(kv("Số cột", df.shape[1]))
    report_lines.append(kv("Tổng doanh số", f"${total_sales:,.0f}"))
    report_lines.append(kv("Số SKU", n_sku))
else:
    st.info("Chưa có dữ liệu. Vui lòng tải lên trên trang Data Upload.")
    report_lines.append(section("2. DỮ LIỆU"))
    report_lines.append("  Chưa có dữ liệu.\n")

# ── 3. Model performance ──────────────────────────────────────────────────────
st.markdown("---")
st.header("3. Hiệu suất model")

if models:
    import plotly.express as px
    history_df = model_registry.get_metrics_history()
    history_df = history_df.sort_values("Version #")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(history_df, x="Version #", y="Test R²", color="Model Type",
                     title="Test R² qua từng phiên bản", text_auto=".3f")
        fig.update_layout(height=320)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig2 = px.bar(history_df, x="Version #", y="Test MAE", color="Model Type",
                      title="Test MAE qua từng phiên bản (thấp = tốt)", text_auto=".0f")
        fig2.update_layout(height=320)
        st.plotly_chart(fig2, use_container_width=True)

    best = max(models, key=lambda m: m["metrics"].get("test_r2", -1))
    active_ver = model_registry.get_active_version()

    report_lines.append(section("3. MODEL PERFORMANCE"))
    report_lines.append(kv("Tổng phiên bản đã train", len(models)))
    report_lines.append(kv("Model active hiện tại", active_ver or "—"))
    report_lines.append(kv("Best model (R²)", f"{best['version']} — R²={best['metrics'].get('test_r2',0):.4f}"))
    for m in models:
        mt = m["metrics"]
        report_lines.append(f"\n  Phiên bản {m['version']} ({m['model_type']}):\n")
        report_lines.append(kv("    R²",   f"{mt.get('test_r2',0):.4f}"))
        report_lines.append(kv("    MAE",  f"${mt.get('test_mae',0):,.2f}"))
        report_lines.append(kv("    RMSE", f"${mt.get('test_rmse',0):,.2f}"))
else:
    st.info("Chưa có model nào được train.")
    report_lines.append(section("3. MODEL PERFORMANCE"))
    report_lines.append("  Chưa có model.\n")

# ── 4. Forecast summary ───────────────────────────────────────────────────────
st.markdown("---")
st.header("4. Tóm tắt dự báo nhu cầu")

if has_forecast:
    fc = st.session_state.forecasts.copy()
    fc["Date"] = pd.to_datetime(fc["Date"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Số ngày dự báo", len(fc))
    c2.metric("Tổng doanh số dự báo", f"${fc['Predicted_Sales'].sum():,.0f}")
    c3.metric("Ngày nhu cầu cao nhất",
              fc.loc[fc["Predicted_Sales"].idxmax(), "Date"].strftime("%d/%m/%Y"))

    report_lines.append(section("4. DỰ BÁO NHU CẦU"))
    report_lines.append(kv("Số ngày dự báo", len(fc)))
    report_lines.append(kv("Tổng dự báo doanh số", f"${fc['Predicted_Sales'].sum():,.0f}"))
    report_lines.append(kv("TB hằng ngày", f"${fc['Predicted_Sales'].mean():,.0f}"))
    report_lines.append(kv("Ngày đỉnh nhu cầu",
        fc.loc[fc["Predicted_Sales"].idxmax(), "Date"].strftime("%d/%m/%Y")))
else:
    st.info("Chưa có dữ liệu dự báo.")
    report_lines.append(section("4. DỰ BÁO NHU CẦU"))
    report_lines.append("  Chưa có dự báo.\n")

# ── 5. Conclusion ─────────────────────────────────────────────────────────────
st.markdown("---")
st.header("5. Kết luận và khuyến nghị")

conclusions = []
if has_model and st.session_state.get("model_metrics"):
    r2 = st.session_state.model_metrics.get("test_r2", 0)
    if r2 >= 0.85:
        conclusions.append(f"✅ Model dự báo đạt độ chính xác cao (R²={r2:.3f}), phù hợp triển khai vận hành.")
    elif r2 >= 0.7:
        conclusions.append(f"⚠️ Model dự báo ở mức chấp nhận (R²={r2:.3f}). Có thể cải thiện bằng cách bổ sung dữ liệu.")
    else:
        conclusions.append(f"❌ Model dự báo chưa đủ chính xác (R²={r2:.3f}). Cần retrain với thêm dữ liệu hoặc tuning.")

if not has_data:
    conclusions.append("📁 Chưa có dữ liệu — cần upload file bán hàng để bắt đầu phân tích.")
if not has_model:
    conclusions.append("🤖 Chưa train model — cần chạy bước huấn luyện trên trang ML Forecasting.")
if not conclusions:
    conclusions.append("✅ Hệ thống đang hoạt động đầy đủ, sẵn sàng phục vụ vận hành kho.")

for c in conclusions:
    st.info(c)

report_lines.append(section("5. KẾT LUẬN"))
for c in conclusions:
    report_lines.append(f"  {c}\n")

# ── Export ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📥 Xuất báo cáo")

report_text = "\n".join(report_lines)
c1, c2 = st.columns(2)

with c1:
    st.download_button(
        "📄 Tải báo cáo (.txt)",
        data=report_text.encode("utf-8"),
        file_name=f"WMS_Report_{now.strftime('%Y%m%d_%H%M')}.txt",
        mime="text/plain",
    )

with c2:
    # Excel export with all sections
    def make_excel() -> bytes:
        buf = BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            pd.DataFrame({"Báo cáo": report_text.split("\n")}).to_excel(
                w, sheet_name="Báo cáo tổng hợp", index=False)
            if has_data:
                df = st.session_state.sales_data
                df.describe().to_excel(w, sheet_name="Data Summary")
            if models:
                model_registry.get_metrics_history().to_excel(
                    w, sheet_name="Model History", index=False)
            if has_forecast:
                st.session_state.forecasts.to_excel(w, sheet_name="Forecast", index=False)
        return buf.getvalue()

    st.download_button(
        "📊 Tải báo cáo (.xlsx)",
        data=make_excel(),
        file_name=f"WMS_Report_{now.strftime('%Y%m%d_%H%M')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

audit("REPORT", f"Xuất báo cáo tổng hợp")
