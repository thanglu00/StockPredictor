"""
Onboarding helper — replaces raw st.error/st.stop() guards with
friendly step-by-step guidance so users always know what to do next.
"""
import streamlit as st

# ── Step definitions (shared across pages) ────────────────────────────────────
STEPS = [
    {
        "id": "data",
        "label": "Tải dữ liệu bán hàng",
        "detail": "Upload file AdidasSalesdata.xlsx hoặc CSV tương đương.",
        "page": "pages/01_Data_Upload.py",
        "icon": "📁",
        "check_key": "sales_data",
    },
    {
        "id": "model",
        "label": "Huấn luyện mô hình ML",
        "detail": "Vào trang ML Forecasting, nhấn Train & Save ML Model.",
        "page": "pages/03_ML_Forecasting.py",
        "icon": "🤖",
        "check_key": "ml_model",
    },
    {
        "id": "forecast",
        "label": "Tạo dự đoán (Generate Forecast)",
        "detail": "Sau khi train xong, nhấn Generate Demand Forecast trên cùng trang.",
        "page": "pages/03_ML_Forecasting.py",
        "icon": "🔮",
        "check_key": "forecasts",
    },
]


def _is_ready(key: str) -> bool:
    return st.session_state.get(key) is not None


def show_progress_bar():
    """
    Render a small progress stepper in the sidebar showing which setup
    steps are done. Always visible once imported by a page.
    """
    total = len(STEPS)
    done = sum(1 for s in STEPS if _is_ready(s["check_key"]))

    st.sidebar.markdown("---")
    st.sidebar.subheader("Tiến độ thiết lập")

    for i, step in enumerate(STEPS):
        ok = _is_ready(step["check_key"])
        icon = "✅" if ok else ("▶️" if i == done else "⬜")
        label = f"{icon} {step['icon']} {step['label']}"
        st.sidebar.caption(label)

    pct = int(done / total * 100)
    st.sidebar.progress(pct, text=f"{done}/{total} bước hoàn thành")


def require(needed_keys: list[str]) -> bool:
    """
    Check if all required session-state keys are populated.
    If any are missing, render a friendly guide and return False
    (caller should st.stop() immediately after).
    If all present, return True.

    Parameters
    ----------
    needed_keys : list of str
        Keys from ['data', 'model', 'forecast']
    """
    step_map = {s["id"]: s for s in STEPS}
    missing = [step_map[k] for k in needed_keys if not _is_ready(step_map[k]["check_key"])]

    if not missing:
        return True

    # ── Friendly guidance UI ─────────────────────────────────────────────────
    st.markdown("---")

    # Overall progress indicator
    total = len(STEPS)
    done = sum(1 for s in STEPS if _is_ready(s["check_key"]))
    pct = int(done / total * 100)

    st.info(
        f"**Trang này cần thêm {len(missing)} bước nữa để hiển thị đầy đủ.**  \n"
        f"Tiến độ hiện tại: {done}/{total} bước hoàn thành ({pct}%)."
    )
    st.progress(pct)

    st.markdown("### Bạn cần thực hiện các bước sau:")

    for i, step in enumerate(missing, start=1):
        with st.container(border=True):
            col_icon, col_body, col_btn = st.columns([0.08, 0.72, 0.20])
            with col_icon:
                st.markdown(f"## {step['icon']}")
            with col_body:
                st.markdown(f"**Bước {i}: {step['label']}**")
                st.caption(step["detail"])
            with col_btn:
                st.page_link(step["page"], label="Đi tới →")

    st.markdown("---")
    st.caption("Hoàn thành các bước trên rồi quay lại trang này để xem đầy đủ nội dung.")
    return False
