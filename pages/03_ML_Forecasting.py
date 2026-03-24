import io
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from utils.ml_models import PromoForecaster
from utils.data_processor import DataProcessor
from utils import model_registry
from utils.auth import require_login, require_role, current_user, audit
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="ML Forecasting - WMS", page_icon="🤖", layout="wide")
if not require_login(): st.stop()
if not require_role(["analyst", "admin"]): st.stop()

from utils.onboarding import require, show_progress_bar
show_progress_bar()
if not require(["data"]):
    st.stop()

is_admin = current_user().get("role") == "admin"

st.title("🤖 ML Forecasting — Two-Stage Promotional Pipeline")
st.markdown(
    "Pipeline 2-stage theo NB2: **Stage 1** phân loại promotional, "
    "**Stage 2** dự báo số lượng SKU trong kỳ khuyến mãi."
)

# ── Helper: load snapshot into session so forecast works without data upload ──
def _load_snapshot_to_session(version: str) -> bool:
    """
    Try to load the training-data snapshot for *version* into session state.
    Returns True if snapshot was loaded, False otherwise.
    Skips if sku_level_data already present (user's own upload takes priority).
    """
    if st.session_state.get("sku_level_data") is not None:
        return False  # user's uploaded data takes priority
    snap = model_registry.load_training_snapshot(version)
    if snap is not None and len(snap) > 0:
        st.session_state["_model_snapshot_df"]       = snap
        st.session_state["_snapshot_loaded_version"] = version
        return True
    st.session_state.pop("_model_snapshot_df", None)
    st.session_state.pop("_snapshot_loaded_version", None)
    return False


# ── Auto-load active model ─────────────────────────────────────────────────
active_version = model_registry.get_active_version()
if active_version and "promo_forecaster" not in st.session_state:
    try:
        payload = model_registry.load_model(active_version)
        if "promo_forecaster" in payload:
            st.session_state.promo_forecaster = payload["promo_forecaster"]
            st.session_state.ml_model = payload["promo_forecaster"].reg_model
            st.session_state.scaler = payload["promo_forecaster"].reg_scaler
            st.session_state.feature_names = payload["promo_forecaster"].feature_cols
            st.session_state.active_model_version = active_version
            st.session_state.model_metrics = payload["metadata"].get("metrics", {})
            src = payload["metadata"].get("training_source", "")
            src_label = {"admin_upload": "Admin Upload", "web_train": "Web Training",
                         "web_tune": "Web Tune"}.get(src, src)
            _snap_ok = _load_snapshot_to_session(active_version)
            _snap_note = "  |  📦 Snapshot data: ✅ sẵn sàng" if _snap_ok else "  |  📦 Snapshot: không có (upload data để dự báo)"
            st.info(f"ℹ️ Đã tải model **{active_version}**"
                    + (f" ({src_label})" if src_label else "")
                    + _snap_note)
    except Exception:
        pass

dp = DataProcessor()

# =============================================================================
# MODEL VERSION SELECTOR — visible to all authorized roles
# =============================================================================
_all_versions = model_registry.list_models()   # newest first

if _all_versions:
    st.markdown("---")
    st.header("📋 Chọn Model Version")

    _src_icon = {"admin_upload": "🔼", "web_train": "🖥️", "web_tune": "🎯"}
    _cur_ver   = st.session_state.get("active_model_version", "")

    # Build display labels for the selectbox
    _ver_labels = {}
    for _m in _all_versions:
        _v   = _m["version"]
        _src = _src_icon.get(_m.get("training_source", ""), "")
        _f1  = _m.get("metrics", {}).get("cls_f1", 0)
        _r2  = _m.get("metrics", {}).get("test_r2", 0)
        _mt  = _m.get("model_type", "—")
        _active_tag = " ✅ (đang dùng)" if _v == _cur_ver else ""
        _ver_labels[_v] = f"{_src} {_v}{_active_tag}  |  {_mt}  |  F1={_f1:.3f}  R²={_r2:.3f}"

    _default_idx = 0
    if _cur_ver and _cur_ver in list(_ver_labels.keys()):
        _default_idx = list(_ver_labels.keys()).index(_cur_ver)

    _selected_ver = st.selectbox(
        "Chọn version muốn dùng:",
        options=list(_ver_labels.keys()),
        format_func=lambda v: _ver_labels[v],
        index=_default_idx,
        key="version_selector",
    )

    # Detail card for selected version
    _sel_meta = next((m for m in _all_versions if m["version"] == _selected_ver), {})
    if _sel_meta:
        _sm = _sel_meta.get("metrics", {})
        _sd = _sel_meta.get("data_info", {})
        col_d1, col_d2, col_d3, col_d4, col_d5 = st.columns(5)
        with col_d1:
            st.metric("F1 (cls)", f"{_sm.get('cls_f1', 0):.4f}")
        with col_d2:
            st.metric("R² (reg)", f"{_sm.get('test_r2', 0):.4f}")
        with col_d3:
            st.metric("MAE", f"{_sm.get('test_mae', 0):.2f}")
        with col_d4:
            st.metric("MAPE", f"{_sm.get('reg_mape', 0):.2f}%")
        with col_d5:
            _ts = _sel_meta.get("trained_at", "")[:10]
            st.metric("Ngày lưu", _ts)
        _notes_txt = _sel_meta.get("notes", "")
        if _notes_txt:
            st.caption(f"📝 Ghi chú: {_notes_txt}")

    col_load, col_set_active = st.columns([1, 1])
    with col_load:
        _already_loaded = _selected_ver == _cur_ver
        if st.button(
            "✅ Đang dùng" if _already_loaded else "🔄 Load version này để dự báo",
            disabled=_already_loaded,
            type="primary" if not _already_loaded else "secondary",
        ):
            with st.spinner(f"Đang load {_selected_ver}..."):
                try:
                    _payload = model_registry.load_model(_selected_ver)
                    if "promo_forecaster" not in _payload:
                        st.error("❌ Version này không chứa PromoForecaster — không thể dùng để dự báo.")
                    else:
                        _fc = _payload["promo_forecaster"]
                        st.session_state.promo_forecaster = _fc
                        st.session_state.ml_model         = _fc.reg_model
                        st.session_state.cls_model        = _fc.cls_model
                        st.session_state.scaler           = _fc.reg_scaler
                        st.session_state.feature_names    = _fc.feature_cols
                        st.session_state.active_model_version = _selected_ver
                        st.session_state.model_metrics    = _payload["metadata"].get("metrics", {})
                        # Clear old forecasts so user re-runs with new model
                        st.session_state.pop("forecasts", None)
                        st.session_state.pop("train_predictions", None)
                        st.session_state.pop("_tune_data", None)
                        # Auto-load snapshot so forecast works without data upload
                        _snap_ok = _load_snapshot_to_session(_selected_ver)
                        audit("switch_model_version", f"Loaded {_selected_ver} for forecasting")
                        _snap_msg = " | 📦 Snapshot data đã sẵn sàng — có thể forecast ngay!" if _snap_ok else " | ⚠️ Không có snapshot — cần upload data."
                        st.success(f"✅ Đã load **{_selected_ver}**!{_snap_msg}")
                        st.rerun()
                except Exception as _e:
                    st.error(f"❌ Không thể load version: {_e}")

    with col_set_active:
        if is_admin and _selected_ver != model_registry.get_active_version():
            if st.button("📌 Đặt làm Active mặc định (Admin)", help="Version này sẽ tự load cho mọi user khi vào trang."):
                try:
                    model_registry.set_active_version(_selected_ver)
                    st.success(f"✅ **{_selected_ver}** đã được đặt làm active mặc định.")
                    st.rerun()
                except Exception as _e:
                    st.error(f"❌ {_e}")

    # Version history table (collapsible)
    with st.expander("📊 Xem toàn bộ lịch sử version", expanded=False):
        _hist_df = model_registry.get_metrics_history()
        if not _hist_df.empty:
            # Highlight active version
            def _highlight_active(row):
                if row.get("Version") == _cur_ver:
                    return ["background-color: #d4edda"] * len(row)
                return [""] * len(row)
            st.dataframe(
                _hist_df.style.apply(_highlight_active, axis=1),
                use_container_width=True,
                hide_index=True,
            )

            if is_admin:
                st.caption("Admin: Xóa version không cần thiết để giải phóng dung lượng.")
                _del_ver = st.selectbox(
                    "Chọn version để xóa:",
                    options=[m["version"] for m in _all_versions
                             if m["version"] != model_registry.get_active_version()],
                    key="delete_version_selector",
                ) if len(_all_versions) > 1 else None

                if _del_ver and st.button("🗑️ Xóa version đã chọn", type="secondary"):
                    try:
                        model_registry.delete_model(_del_ver)
                        st.success(f"✅ Đã xóa **{_del_ver}**.")
                        st.rerun()
                    except Exception as _e:
                        st.error(f"❌ {_e}")
        else:
            st.info("Chưa có version nào trong registry.")
else:
    st.info("ℹ️ Chưa có model version nào được lưu. "
            + ("Upload hoặc train model để bắt đầu." if is_admin
               else "Liên hệ Admin để upload model."))

# Defaults used by Step 6 / sidebar for non-admin paths
forecast_days = 30
has_sku_data = "sku_level_data" in st.session_state and st.session_state.sku_level_data is not None
train_data = None      # populated inside the admin block; Step 6 uses session state
data_source = "N/A"

# =============================================================================
# ADMIN: Upload fine-tuned model
# =============================================================================
if is_admin:
    st.markdown("---")
    st.header("🔼 Admin: Upload Model Đã Fine-tune")
    st.markdown(
        "Admin train model tại **local / notebook**, xuất ra file `.joblib`, "
        "rồi upload lên đây để mọi người dùng — không cần train trên server."
    )

    with st.expander("📤 Upload Model File", expanded=not bool("promo_forecaster" in st.session_state)):
        col_up1, col_up2 = st.columns([2, 1])
        with col_up1:
            uploaded_file = st.file_uploader(
                "Chọn file model (.joblib)",
                type=["joblib"],
                help="File phải chứa dict với key 'promo_forecaster' hoặc là PromoForecaster object.",
            )
            upload_notes = st.text_input(
                "Ghi chú (tùy chọn)",
                placeholder="VD: RF+XGB tuned 50iter, F1=0.92, R²=0.85 — tốt hơn v3",
            )
        with col_up2:
            st.markdown("**Định dạng file:**")
            st.code(
                "import joblib\n\n"
                "# Sau khi train xong trong notebook:\n"
                "joblib.dump(\n"
                "  {'promo_forecaster': forecaster},\n"
                "  'my_model.joblib'\n"
                ")",
                language="python",
            )

        if uploaded_file is not None:
            file_bytes = uploaded_file.read()
            st.write(f"File: **{uploaded_file.name}** ({len(file_bytes)/1024:.1f} KB)")
            if st.button("✅ Đăng ký model này", type="primary"):
                with st.spinner("Đang validate và lưu model..."):
                    try:
                        version = model_registry.register_uploaded_model(
                            file_bytes=file_bytes,
                            notes=upload_notes,
                            uploaded_by=current_user().get("username", "admin"),
                        )
                        # Load into session immediately
                        payload = model_registry.load_model(version)
                        fc_up = payload["promo_forecaster"]
                        st.session_state.promo_forecaster = fc_up
                        st.session_state.ml_model = fc_up.reg_model
                        st.session_state.cls_model = fc_up.cls_model
                        st.session_state.scaler = fc_up.reg_scaler
                        st.session_state.feature_names = fc_up.feature_cols
                        st.session_state.active_model_version = version
                        st.session_state.model_metrics = payload["metadata"].get("metrics", {})
                        _load_snapshot_to_session(version)
                        audit("upload_model", f"Uploaded model {version}")
                        st.success(f"✅ Đã đăng ký **{version}** — model sẵn sàng cho tất cả người dùng!")
                        st.rerun()
                    except ValueError as e:
                        st.error(f"❌ {e}")
                    except Exception as e:
                        st.error(f"❌ Lỗi không xác định: {e}")

    # Export current model in session
    if "promo_forecaster" in st.session_state:
        with st.expander("⬇️ Xuất Model Hiện Tại (.joblib)"):
            st.markdown(
                "Tải về model đang active để chia sẻ, fine-tune ở local, "
                "hoặc backup trước khi train lại."
            )
            fc_exp = st.session_state.promo_forecaster
            export_payload = {
                "promo_forecaster": fc_exp,
                "model": fc_exp.reg_model,
                "scaler": fc_exp.reg_scaler,
                "feature_names": fc_exp.feature_cols,
                "target_name": "units_sold",
            }
            buf_exp = io.BytesIO()
            joblib.dump(export_payload, buf_exp)
            buf_exp.seek(0)
            ver_label = st.session_state.get("active_model_version", "current")
            st.download_button(
                label="⬇️ Download Model File",
                data=buf_exp,
                file_name=f"wms_model_{ver_label}_{datetime.now().strftime('%Y%m%d')}.joblib",
                mime="application/octet-stream",
            )
            st.caption(
                f"Classifier: {fc_exp.cls_algorithm} | "
                f"Regressor: {fc_exp.reg_algorithm} | "
                f"Features: {len(fc_exp.feature_cols)}"
            )

# Non-admin notice
if not is_admin:
    if "promo_forecaster" not in st.session_state:
        st.info(
            "ℹ️ Chưa có model nào được tải. "
            "Vui lòng liên hệ **Admin** để upload model đã fine-tune."
        )

# =============================================================================
# ADMIN-ONLY: Training pipeline (Steps 0 → 4)
# =============================================================================
if is_admin:

    # ── Helper ────────────────────────────────────────────────────────────────
    def prepare_training_data_from_sales(sales_df):
        """Fallback khi không có SKU-level data — dùng sales_data gốc."""
        df = sales_df.copy()
        df.columns = df.columns.str.strip()
        date_col = next((c for c in ['Invoice Date', 'date', 'Date'] if c in df.columns), None)
        if date_col:
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
            df['date'] = df[date_col]
            df['year'] = df['date'].dt.year
            df['month'] = df['date'].dt.month
            df['day'] = df['date'].dt.day
            df['day_of_week'] = df['date'].dt.dayofweek
            df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
            df['quarter'] = df['date'].dt.quarter
            df['season'] = df['date'].dt.month % 12 // 3 + 1

        qty_col = next((c for c in ['Units Sold', 'units_sold'] if c in df.columns), None)
        if qty_col and qty_col != 'units_sold':
            df['units_sold'] = pd.to_numeric(
                df[qty_col].astype(str).str.replace(',', ''), errors='coerce').fillna(0)
        elif qty_col is None:
            target = next((c for c in ['Total Sales', 'total_sales'] if c in df.columns), None)
            if target:
                df['units_sold'] = pd.to_numeric(
                    df[target].astype(str).str.replace('$', '').str.replace(',', ''),
                    errors='coerce').fillna(0)

        for c in ['Region', 'State', 'City', 'Retailer', 'Sales Method', 'Product']:
            if c in df.columns:
                df[c.lower().replace(' ', '_')] = df[c].fillna('Unknown').astype(str)

        df['sku_id'] = df.get('product', df.get('Product', pd.Series(['SKU'] * len(df))))
        df['historical_sales'] = df['units_sold']
        df['sales_lag_7'] = 0
        df['sales_lag_30'] = 0
        df['rolling_7'] = 0
        df['discount_rate'] = 0
        df['reviews_count'] = 0
        df['average_rating'] = 0
        df['category_group'] = df.get('product', df.get('Product', pd.Series(['Unknown'] * len(df))))

        df['is_promotional'] = 0
        df['event_name'] = 'Regular'
        if 'date' in df.columns:
            for year in range(int(df['date'].dt.year.min()), int(df['date'].dt.year.max()) + 1):
                promo_periods = [
                    (f'{year}-01-01', f'{year}-01-05', f'New Year {year}'),
                    (f'{year}-03-15', f'{year}-03-21', f'Spring Sale {year}'),
                    (f'{year}-08-01', f'{year}-08-15', f'Back to School {year}'),
                    (f'{year}-11-25', f'{year}-11-28', f'Black Friday {year}'),
                    (f'{year}-12-20', f'{year}-12-26', f'Holiday Sale {year}'),
                ]
                for start, end, name in promo_periods:
                    try:
                        mask = (df['date'] >= pd.Timestamp(start)) & (df['date'] <= pd.Timestamp(end))
                        df.loc[mask, 'is_promotional'] = 1
                        df.loc[mask, 'event_name'] = name
                    except Exception:
                        continue
        return df

    # ── Resolve training data ──────────────────────────────────────────────────
    if has_sku_data:
        train_data = st.session_state.sku_level_data.copy()
        data_source = "SKU-level (NB1 explosion)"
    else:
        train_data = prepare_training_data_from_sales(st.session_state.sales_data)
        data_source = "Sales data gốc (không có explosion)"

    # ── Step 0: Data explosion status ─────────────────────────────────────────
    st.markdown("---")
    st.header("📦 Bước 0: Dữ liệu SKU-Level (NB1)")

    has_product = "product_metadata" in st.session_state and st.session_state.product_metadata is not None

    col_s0a, col_s0b = st.columns(2)
    with col_s0a:
        if has_sku_data:
            sdf = st.session_state.sku_level_data
            st.success(f"✅ SKU-level data sẵn sàng: **{len(sdf):,}** records, "
                       f"**{sdf['sku_id'].nunique():,}** SKUs")
            if 'is_promotional' in sdf.columns:
                promo_rate = sdf['is_promotional'].mean()
                st.write(f"- Tỷ lệ Promotional: **{promo_rate:.1%}**")
            if 'category_group' in sdf.columns:
                st.write(f"- Danh mục: {list(sdf['category_group'].unique())}")
        else:
            st.info("ℹ️ Chưa có dữ liệu SKU-level. "
                    "Nếu có Product Metadata, nhấn nút bên dưới để explode.")

    with col_s0b:
        if has_product and not has_sku_data:
            if st.button("💥 Explode Category → SKU Level", type="primary"):
                with st.spinner("Đang map category → SKU và explode..."):
                    sales = st.session_state.sales_data.copy()
                    meta = st.session_state.product_metadata.copy()
                    exploded, group_mapping, logs = dp.explode_to_sku_level(sales, meta)
                    for msg in logs:
                        st.write(msg)
                    if exploded is not None and len(exploded) > 0:
                        featured = dp.engineer_sku_features(exploded, meta, group_mapping)
                        st.session_state.sku_level_data = featured
                        st.session_state.group_mapping = group_mapping
                        st.success(f"✅ Hoàn tất! {len(featured):,} records")
                        st.rerun()
                    else:
                        st.error("❌ Explosion thất bại. Kiểm tra lại dữ liệu.")
        elif has_sku_data:
            if st.button("🔄 Explode lại (reset)"):
                del st.session_state.sku_level_data
                st.rerun()

    if not has_sku_data:
        st.info("💡 Nếu không có Product Metadata, hệ thống vẫn train được "
                "dựa trên sales_data gốc (không có SKU-level explosion).")

    # ── Step 1: Feature Engineering preview ───────────────────────────────────
    st.markdown("---")
    st.header("🔧 Bước 1: Feature Engineering")
    st.caption(f"📌 Nguồn dữ liệu: **{data_source}**")

    with st.expander("📊 Xem phân phối dữ liệu", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Tổng records", f"{len(train_data):,}")
        with col2:
            st.metric("Unique SKUs", f"{train_data['sku_id'].nunique():,}" if 'sku_id' in train_data.columns else "N/A")
        with col3:
            promo_rate = train_data['is_promotional'].mean() if 'is_promotional' in train_data.columns else 0
            st.metric("Promotional rate", f"{promo_rate:.1%}")
        with col4:
            if 'date' in train_data.columns:
                date_range = f"{train_data['date'].min().date()} → {train_data['date'].max().date()}"
            else:
                date_range = "N/A"
            st.metric("Date range", date_range)

        if 'is_promotional' in train_data.columns and 'date' in train_data.columns:
            promo_timeline = train_data.groupby('date')['is_promotional'].mean().reset_index()
            fig = px.area(promo_timeline, x='date', y='is_promotional',
                          title="Tỷ lệ Promotional theo thời gian",
                          labels={'is_promotional': 'Tỷ lệ promotional', 'date': 'Ngày'})
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

    # ── Step 2: Model configuration ───────────────────────────────────────────
    st.markdown("---")
    st.header("⚙️ Bước 2: Cấu hình Pipeline")

    # Show merge status banner if data was merged on Data Upload page
    if st.session_state.get("_data_is_merged"):
        _mi = st.session_state.get("_merge_info", {})
        st.success(
            f"🔀 **Data đã gộp sẵn sàng để train:** "
            f"{_mi.get('snapshot_rows',0):,} rows (snapshot {_mi.get('from_version','')}) "
            f"+ {_mi.get('new_rows',0):,} rows (mới) = **{_mi.get('merged_rows',0):,} rows tổng**. "
            "Model mới sẽ học từ toàn bộ data gộp này."
        )

    st.warning(
        "⚠️ **Lưu ý khi deploy:** Web training tốn tài nguyên server. "
        "Khuyến nghị train tại local / notebook rồi upload model qua phần **Admin: Upload** ở trên.",
        icon="⚠️",
    )

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        st.subheader("Stage 1 — Classifier")
        cls_algo = st.selectbox(
            "Thuật toán phân loại",
            PromoForecaster.CLS_ALGORITHMS,
            help="Phân loại SKU-day là promotional hay non-promotional"
        )

    with col_cfg2:
        st.subheader("Stage 2 — Regressor")
        reg_algo = st.selectbox(
            "Thuật toán dự báo số lượng",
            PromoForecaster.REG_ALGORITHMS,
            help="Dự báo units_sold cho những ngày promotional"
        )

    with col_cfg3:
        st.subheader("Temporal Split")
        train_ratio = st.slider("Train set (%)", 50, 80, 70) / 100
        val_ratio = st.slider("Validation set (%)", 10, 30, 15) / 100
        forecast_days = st.number_input("Forecast horizon (ngày)", 7, 365, 30)

    training_notes = st.text_input(
        "Ghi chú training",
        placeholder="VD: Thêm lag features, thử RF cho Stage 2, ..."
    )

    mode_options = ["Nhanh (1 thuật toán mỗi stage)", "Đầy đủ (so sánh tất cả model)"]
    train_mode = st.radio("Chế độ training", mode_options, horizontal=True)
    compare_all = (train_mode == mode_options[1])

    # ── Step 3: Training ──────────────────────────────────────────────────────
    st.markdown("---")
    st.header("🚀 Bước 3: Train Model")

    if st.button("▶️ Bắt đầu Train Pipeline", type="primary"):
        with st.spinner("Đang train two-stage pipeline..."):
            try:
                df_train = train_data.copy()
                if 'date' not in df_train.columns:
                    st.error("❌ Cần cột 'date' để thực hiện temporal split.")
                    st.stop()
                df_train = df_train.dropna(subset=['date', 'units_sold'])
                df_train = df_train[df_train['units_sold'] >= 0]

                forecaster = PromoForecaster()

                progress_bar = st.progress(0, "Đang chuẩn bị feature matrix...")
                X, y_cls, y_reg = forecaster.build_feature_matrix(df_train, fit_encoders=True)

                if y_cls is None or len(np.unique(y_cls)) < 2:
                    st.warning("⚠️ Chỉ có 1 class trong is_promotional. Kiểm tra lại dữ liệu promotional.")
                    if y_cls is not None:
                        st.write(f"Phân phối: {np.bincount(y_cls)}")

                progress_bar.progress(20, "Đang temporal split...")

                train_df, val_df, test_df = forecaster.temporal_split(df_train, train_ratio, val_ratio)

                st.write("**Temporal Split:**")
                col_sp1, col_sp2, col_sp3 = st.columns(3)
                with col_sp1:
                    promo_tr = train_df['is_promotional'].mean() if 'is_promotional' in train_df.columns else 0
                    st.metric(f"Train: {len(train_df):,} records", f"Promo: {promo_tr:.1%}")
                with col_sp2:
                    promo_v = val_df['is_promotional'].mean() if 'is_promotional' in val_df.columns else 0
                    st.metric(f"Validation: {len(val_df):,} records", f"Promo: {promo_v:.1%}")
                with col_sp3:
                    promo_t = test_df['is_promotional'].mean() if 'is_promotional' in test_df.columns else 0
                    st.metric(f"Test: {len(test_df):,} records", f"Promo: {promo_t:.1%}")

                X_tr, y_cls_tr, y_reg_tr = forecaster.build_feature_matrix(train_df, fit_encoders=True)
                X_v, y_cls_v, y_reg_v = forecaster.build_feature_matrix(val_df, fit_encoders=False)
                X_te, y_cls_te, y_reg_te = forecaster.build_feature_matrix(test_df, fit_encoders=False)

                progress_bar.progress(35, "Stage 1: Training classifier...")

                if compare_all:
                    st.subheader("Stage 1 — So sánh Classifiers")
                    cls_compare_df = forecaster.compare_classifiers(X_tr, y_cls_tr, X_v, y_cls_v)
                    st.dataframe(cls_compare_df, use_container_width=True)
                    best_cls_algo = cls_compare_df.iloc[0]['Model']
                    st.success(f"✅ Best classifier: **{best_cls_algo}** (F1={cls_compare_df.iloc[0]['f1']:.4f})")
                else:
                    forecaster.train_stage1(X_tr, y_cls_tr, X_v, y_cls_v, cls_algo)

                cls_metrics = forecaster.cls_metrics

                progress_bar.progress(60, "Stage 2: Training regressor...")

                promo_mask_tr = y_cls_tr == 1
                promo_mask_v = y_cls_v == 1

                X_tr_promo = X_tr[promo_mask_tr]
                y_reg_tr_promo = y_reg_tr[promo_mask_tr]
                X_v_promo = X_v[promo_mask_v]
                y_reg_v_promo = y_reg_v[promo_mask_v]

                st.write(f"Promotional training records: **{promo_mask_tr.sum():,}** / {len(X_tr):,}")

                if promo_mask_tr.sum() == 0:
                    st.warning("⚠️ Không có promotional records trong training set — Stage 2 sẽ train trên toàn bộ data.")
                    X_tr_promo = X_tr
                    y_reg_tr_promo = y_reg_tr
                    X_v_promo = X_v
                    y_reg_v_promo = y_reg_v

                if compare_all:
                    st.subheader("Stage 2 — So sánh Regressors")
                    reg_compare_df = forecaster.compare_regressors(
                        X_tr_promo, y_reg_tr_promo, X_v_promo, y_reg_v_promo
                    )
                    st.dataframe(reg_compare_df, use_container_width=True)
                    best_reg_algo = reg_compare_df.iloc[0]['Model']
                    st.success(f"✅ Best regressor: **{best_reg_algo}** (R²={reg_compare_df.iloc[0]['r2']:.4f})")
                else:
                    forecaster.train_stage2(X_tr_promo, y_reg_tr_promo, X_v_promo, y_reg_v_promo, reg_algo)

                reg_metrics = forecaster.reg_metrics

                progress_bar.progress(80, "Đánh giá trên test set...")

                test_cls_pred = forecaster.cls_model.predict(
                    forecaster.cls_scaler.transform(X_te) if forecaster.cls_needs_scale else X_te
                )
                from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
                test_cls_metrics = {
                    'accuracy': float(accuracy_score(y_cls_te, test_cls_pred)),
                    'f1': float(f1_score(y_cls_te, test_cls_pred, zero_division=0)),
                    'precision': float(precision_score(y_cls_te, test_cls_pred, zero_division=0)),
                    'recall': float(recall_score(y_cls_te, test_cls_pred, zero_division=0)),
                }

                promo_mask_te = y_cls_te == 1
                test_reg_metrics = {}
                if promo_mask_te.sum() > 0:
                    X_te_promo = X_te[promo_mask_te]
                    y_te_promo = y_reg_te[promo_mask_te]
                    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
                    X_te_reg = forecaster.reg_scaler.transform(X_te_promo) if forecaster.reg_needs_scale else X_te_promo
                    y_te_pred = np.maximum(forecaster.reg_model.predict(X_te_reg), 0)
                    test_reg_metrics = {
                        'mae': float(mean_absolute_error(y_te_promo, y_te_pred)),
                        'rmse': float(np.sqrt(mean_squared_error(y_te_promo, y_te_pred))),
                        'r2': float(r2_score(y_te_promo, y_te_pred)),
                    }

                combined_metrics = forecaster.get_combined_metrics()
                combined_metrics.update({
                    'test_cls_f1': test_cls_metrics.get('f1', 0),
                    'test_cls_accuracy': test_cls_metrics.get('accuracy', 0),
                    'test_reg_r2': test_reg_metrics.get('r2', 0),
                    'test_reg_mae': test_reg_metrics.get('mae', 0),
                })

                progress_bar.progress(90, "Lưu model vào registry...")

                # Compute data fingerprint for staleness detection
                _fp = model_registry.compute_data_fingerprint(df_train)
                _merge_info = st.session_state.get("_merge_info", {})
                _date_range = date_range if 'date_range' in dir() else "N/A"
                data_info = {
                    "n_rows": int(len(df_train)),
                    "n_skus": int(df_train['sku_id'].nunique()) if 'sku_id' in df_train.columns else 0,
                    "n_features": int(len(forecaster.feature_cols)),
                    "date_range": _date_range,
                    "data_source": data_source,
                    "approach": "Two-stage promotional forecasting",
                    # Fingerprint fields (used for staleness detection)
                    "data_hash": _fp["data_hash"],
                    "date_min": _fp["date_min"],
                    "date_max": _fp["date_max"],
                    # Merge info (if data was merged before training)
                    "merged_from": _merge_info.get("from_version", ""),
                    "snapshot_rows": _merge_info.get("snapshot_rows", 0),
                    "new_rows": _merge_info.get("new_rows", 0),
                }

                version = model_registry.save_model(
                    model=forecaster.reg_model,
                    scaler=forecaster.reg_scaler,
                    feature_names=forecaster.feature_cols,
                    target_name='units_sold',
                    metrics=combined_metrics,
                    model_type=f"2-Stage: {forecaster.cls_algorithm} + {forecaster.reg_algorithm}",
                    data_info=data_info,
                    notes=training_notes,
                    extra={"promo_forecaster": forecaster},
                    training_source="web_train",
                )

                # Save training data snapshot for future incremental retraining
                progress_bar.progress(95, "Lưu training data snapshot...")
                try:
                    model_registry.save_training_snapshot(version, df_train)
                except Exception:
                    pass  # Non-critical; proceed even if snapshot fails

                st.session_state.promo_forecaster = forecaster
                st.session_state.ml_model = forecaster.reg_model
                st.session_state.cls_model = forecaster.cls_model
                st.session_state.scaler = forecaster.reg_scaler
                st.session_state.feature_names = forecaster.feature_cols
                st.session_state.model_metrics = combined_metrics
                st.session_state.active_model_version = version
                st.session_state.sku_level_data = df_train
                # Clear merge state since it's now baked into the new model
                for _k in ["_data_is_merged", "_merge_info", "_retrain_mode",
                           "_active_ver_for_merge"]:
                    st.session_state.pop(_k, None)

                st.session_state._tune_data = {
                    'X_tr': X_tr, 'y_cls_tr': y_cls_tr, 'y_reg_tr': y_reg_tr,
                    'X_v':  X_v,  'y_cls_v':  y_cls_v,  'y_reg_v':  y_reg_v,
                    'X_tr_promo': X_tr_promo, 'y_reg_tr_promo': y_reg_tr_promo,
                    'X_v_promo':  X_v_promo,  'y_reg_v_promo':  y_reg_v_promo,
                }

                st.session_state.train_predictions = {
                    'y_cls_val': y_cls_v,
                    'y_cls_pred': forecaster.cls_model.predict(
                        forecaster.cls_scaler.transform(X_v) if forecaster.cls_needs_scale else X_v
                    ),
                    'y_reg_val': y_reg_v_promo,
                    'y_reg_pred': np.maximum(
                        forecaster.reg_model.predict(
                            forecaster.reg_scaler.transform(X_v_promo) if forecaster.reg_needs_scale else X_v_promo
                        ), 0
                    ) if len(X_v_promo) > 0 else np.array([]),
                    'test_cls': test_cls_metrics,
                    'test_reg': test_reg_metrics,
                }

                progress_bar.progress(100, "Hoàn tất!")
                audit('train_model',
                      f'Trained {version} — {forecaster.cls_algorithm} + {forecaster.reg_algorithm}')

                _snap_saved = model_registry.has_training_snapshot(version)
                st.success(
                    f"✅ Pipeline trained & saved as **{version}**! "
                    + ("Snapshot data đã lưu → có thể gộp khi có data mới. " if _snap_saved else "")
                    + "Dùng nút Export ở trên để tải về model."
                )

            except Exception as e:
                st.error(f"❌ Lỗi training: {str(e)}")
                import traceback
                st.code(traceback.format_exc())

    # ── Step 4: Auto-Tune ─────────────────────────────────────────────────────
    if "promo_forecaster" in st.session_state and "_tune_data" in st.session_state:
        st.markdown("---")
        st.header("🎯 Bước 4: Auto-Tune Hyperparameters")
        st.markdown(
            "Tìm tự động bộ siêu tham số tốt nhất bằng **Temporal-aware RandomizedSearch** "
            "(dùng đúng train/val split theo thời gian, không dùng cross-validation ngẫu nhiên)."
        )

        fc_cur = st.session_state.promo_forecaster
        td = st.session_state._tune_data

        col_t1, col_t2, col_t3 = st.columns(3)
        with col_t1:
            tune_target = st.selectbox(
                "Tune stage nào?",
                ["Cả hai (Stage 1 + Stage 2)", "Stage 1 — Classifier", "Stage 2 — Regressor"],
            )
        with col_t2:
            n_iter = st.slider("Số lần thử (iterations)", min_value=5, max_value=50, value=20, step=5,
                               help="Mỗi iteration = 1 bộ tham số ngẫu nhiên.")
        with col_t3:
            st.markdown("**Thuật toán đang dùng:**")
            st.write(f"- Stage 1: `{fc_cur.cls_algorithm}`")
            st.write(f"- Stage 2: `{fc_cur.reg_algorithm}`")

        has_cls_space = fc_cur.cls_algorithm in PromoForecaster._TUNE_SPACES_CLS
        has_reg_space = fc_cur.reg_algorithm in PromoForecaster._TUNE_SPACES_REG
        if not has_cls_space and not has_reg_space:
            st.warning("⚠️ Thuật toán hiện tại chưa có search space cho auto-tune.")
        else:
            if st.button("🔍 Bắt đầu Auto-Tune", type="primary"):
                do_cls = tune_target in ["Cả hai (Stage 1 + Stage 2)", "Stage 1 — Classifier"]
                if do_cls and has_cls_space:
                    st.subheader("🔧 Tuning Stage 1 — Classifier")
                    cls_before = fc_cur.cls_metrics.get('f1', 0)
                    prog_cls = st.progress(0, f"Stage 1 — 0/{n_iter} combinations...")

                    def cls_progress_cb(done, total):
                        prog_cls.progress(done / total, f"Stage 1 — {done}/{total} combinations...")

                    best_cls_params, cls_tune_df = fc_cur.tune_stage1(
                        td['X_tr'], td['y_cls_tr'], td['X_v'], td['y_cls_v'],
                        algorithm=fc_cur.cls_algorithm, n_iter=n_iter,
                        progress_cb=cls_progress_cb,
                    )
                    prog_cls.progress(1.0, "Stage 1 — Hoàn tất!")
                    cls_after = fc_cur.cls_metrics.get('f1', 0)

                    col_cb, col_ca = st.columns(2)
                    with col_cb:
                        st.metric("F1 trước khi tune", f"{cls_before:.4f}")
                    with col_ca:
                        st.metric("F1 sau khi tune", f"{cls_after:.4f}",
                                  delta=f"{cls_after - cls_before:+.4f}", delta_color="normal")
                    if best_cls_params:
                        st.write("**Best params:**"); st.json(best_cls_params)
                    if len(cls_tune_df) > 0:
                        with st.expander("📋 Chi tiết iterations (Stage 1)"):
                            param_cols = [c for c in cls_tune_df.columns if c.startswith('param_')]
                            show = [c for c in ['Iteration', 'F1', 'Accuracy', 'Precision', 'Recall', 'AUC'] + param_cols
                                    if c in cls_tune_df.columns]
                            st.dataframe(cls_tune_df[show], use_container_width=True, hide_index=True)

                do_reg = tune_target in ["Cả hai (Stage 1 + Stage 2)", "Stage 2 — Regressor"]
                if do_reg and has_reg_space:
                    st.subheader("🔧 Tuning Stage 2 — Regressor")
                    reg_before = fc_cur.reg_metrics.get('r2', 0)
                    if len(td['X_tr_promo']) == 0:
                        st.warning("⚠️ Không có promotional records để tune Stage 2.")
                    else:
                        prog_reg = st.progress(0, f"Stage 2 — 0/{n_iter} combinations...")

                        def reg_progress_cb(done, total):
                            prog_reg.progress(done / total, f"Stage 2 — {done}/{total} combinations...")

                        best_reg_params, reg_tune_df = fc_cur.tune_stage2(
                            td['X_tr_promo'], td['y_reg_tr_promo'],
                            td['X_v_promo'], td['y_reg_v_promo'],
                            algorithm=fc_cur.reg_algorithm, n_iter=n_iter,
                            progress_cb=reg_progress_cb,
                        )
                        prog_reg.progress(1.0, "Stage 2 — Hoàn tất!")
                        reg_after = fc_cur.reg_metrics.get('r2', 0)

                        col_rb, col_ra = st.columns(2)
                        with col_rb:
                            st.metric("R² trước khi tune", f"{reg_before:.4f}")
                        with col_ra:
                            st.metric("R² sau khi tune", f"{reg_after:.4f}",
                                      delta=f"{reg_after - reg_before:+.4f}", delta_color="normal")
                        if best_reg_params:
                            st.write("**Best params:**"); st.json(best_reg_params)
                        if len(reg_tune_df) > 0:
                            with st.expander("📋 Chi tiết iterations (Stage 2)"):
                                param_cols = [c for c in reg_tune_df.columns if c.startswith('param_')]
                                show = [c for c in ['Iteration', 'R2', 'MAE', 'RMSE', 'MAPE'] + param_cols
                                        if c in reg_tune_df.columns]
                                st.dataframe(reg_tune_df[show], use_container_width=True, hide_index=True)

                # Update session
                st.session_state.promo_forecaster = fc_cur
                st.session_state.ml_model = fc_cur.reg_model
                st.session_state.cls_model = fc_cur.cls_model
                mm = st.session_state.model_metrics
                mm['cls_f1'] = fc_cur.cls_metrics.get('f1', mm.get('cls_f1', 0))
                mm['reg_r2'] = fc_cur.reg_metrics.get('r2', mm.get('reg_r2', 0))
                st.session_state.model_metrics = mm

                # Update registry with tuned model
                if "active_model_version" in st.session_state:
                    try:
                        tune_payload = {
                            "promo_forecaster": fc_cur,
                            "model": fc_cur.reg_model,
                            "scaler": fc_cur.reg_scaler,
                            "feature_names": fc_cur.feature_cols,
                            "target_name": "units_sold",
                        }
                        tune_version = model_registry.save_model(
                            model=fc_cur.reg_model,
                            scaler=fc_cur.reg_scaler,
                            feature_names=fc_cur.feature_cols,
                            target_name='units_sold',
                            metrics=mm,
                            model_type=f"Tuned: {fc_cur.cls_algorithm} + {fc_cur.reg_algorithm}",
                            data_info={"tuned_from": st.session_state.active_model_version},
                            notes=f"Auto-tuned {n_iter} iterations",
                            extra={"promo_forecaster": fc_cur},
                            training_source="web_tune",
                        )
                        st.session_state.active_model_version = tune_version
                        audit("tune_model", f"Tuned → {tune_version}")
                    except Exception:
                        pass

                st.success("✅ Auto-tune hoàn tất! Model đã được cập nhật. "
                           "Dùng nút Export ở trên để tải về model đã tune.")

# =============================================================================
# ALL ROLES: Model Performance (Step 5)
# =============================================================================
if "promo_forecaster" in st.session_state and "model_metrics" in st.session_state:
    st.markdown("---")
    st.header("📊 Bước 5: Kết quả Đánh giá Model")

    metrics = st.session_state.model_metrics
    ver = st.session_state.get("active_model_version", "")

    # Show training source badge
    if ver:
        src_map = {"admin_upload": "🔼 Admin Upload", "web_train": "🖥️ Web Training",
                   "web_tune": "🎯 Auto-Tune"}
        try:
            reg_models = model_registry.list_models()
            active_meta = next((m for m in reg_models if m["version"] == ver), {})
            src = active_meta.get("training_source", "")
            src_badge = src_map.get(src, src)
        except Exception:
            src_badge = ""

        fc_disp = st.session_state.promo_forecaster
        st.caption(
            f"Version: **{ver}** | Source: **{src_badge}** | "
            f"Classifier: {fc_disp.cls_algorithm} | Regressor: {fc_disp.reg_algorithm}"
        )

    st.subheader("🏷️ Stage 1 — Promotional Classification")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("F1 Score", f"{metrics.get('cls_f1', 0):.4f}",
                  delta=f"Test: {metrics.get('test_cls_f1', 0):.4f}")
    with c2:
        st.metric("Accuracy", f"{metrics.get('cls_accuracy', 0):.4f}")
    with c3:
        st.metric("Precision", f"{metrics.get('cls_precision', 0):.4f}")
    with c4:
        st.metric("Recall", f"{metrics.get('cls_recall', 0):.4f}")
    with c5:
        st.metric("AUC", f"{metrics.get('cls_auc', 0):.4f}")

    st.subheader("📦 Stage 2 — Quantity Regression (Promotional SKUs)")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("R² (Val)", f"{metrics.get('test_r2', 0):.4f}",
                  delta=f"Test: {metrics.get('test_reg_r2', 0):.4f}")
    with c2:
        st.metric("MAE (Val)", f"{metrics.get('test_mae', 0):.2f} units",
                  delta=f"Test: {metrics.get('test_reg_mae', 0):.2f}")
    with c3:
        st.metric("RMSE (Val)", f"{metrics.get('test_rmse', 0):.2f}")
    with c4:
        st.metric("MAPE", f"{metrics.get('reg_mape', 0):.2f}%")

    if "train_predictions" in st.session_state:
        preds = st.session_state.train_predictions
        tab1, tab2, tab3 = st.tabs(
            ["🏷️ Confusion Matrix", "📦 Actual vs Predicted", "🎯 Feature Importance"]
        )

        with tab1:
            if len(preds['y_cls_val']) > 0:
                from sklearn.metrics import confusion_matrix
                cm = confusion_matrix(preds['y_cls_val'], preds['y_cls_pred'])
                labels = ['Non-Promo', 'Promotional']
                fig = go.Figure(data=go.Heatmap(
                    z=cm, x=labels, y=labels,
                    text=cm, texttemplate="%{text}",
                    colorscale='Blues'
                ))
                fig.update_layout(
                    title="Confusion Matrix — Promotional Classification (Validation)",
                    xaxis_title="Predicted", yaxis_title="Actual", height=400
                )
                st.plotly_chart(fig, use_container_width=True)

                if cm.shape == (2, 2):
                    tn, fp, fn, tp = cm.ravel()
                    st.subheader("💰 Business Impact Analysis (NB3)")
                    bi1, bi2, bi3 = st.columns(3)
                    with bi1:
                        capture_rate = tp / (tp + fn) if (tp + fn) > 0 else 0
                        st.metric("Opportunity Capture Rate", f"{capture_rate:.1%}")
                    with bi2:
                        st.metric("Missed Promo SKUs (FN)", f"{fn:,}")
                    with bi3:
                        st.metric("Over-prepared (FP)", f"{fp:,}")

        with tab2:
            if len(preds['y_reg_val']) > 0 and len(preds['y_reg_pred']) > 0:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=preds['y_reg_val'], y=preds['y_reg_pred'],
                    mode='markers',
                    marker=dict(color='steelblue', opacity=0.5, size=4),
                    name='Dự báo vs Thực tế'
                ))
                min_v = float(min(preds['y_reg_val'].min(), preds['y_reg_pred'].min()))
                max_v = float(max(preds['y_reg_val'].max(), preds['y_reg_pred'].max()))
                fig.add_trace(go.Scatter(
                    x=[min_v, max_v], y=[min_v, max_v],
                    mode='lines', name='Perfect fit',
                    line=dict(color='red', dash='dash')
                ))
                fig.update_layout(
                    title="Actual vs Predicted units_sold (Promotional SKUs — Validation)",
                    xaxis_title="Actual", yaxis_title="Predicted", height=420
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Không đủ promotional records trong validation set để vẽ biểu đồ.")

        with tab3:
            fc = st.session_state.promo_forecaster
            col_fi1, col_fi2 = st.columns(2)
            with col_fi1:
                fi_cls = fc.get_feature_importance(top_n=12, stage='cls')
                if fi_cls is not None:
                    fig = px.bar(fi_cls, x='Importance', y='Feature', orientation='h',
                                 title="Stage 1 — Feature Importance (Classifier)",
                                 color='Importance', color_continuous_scale='Blues')
                    fig.update_layout(height=400, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
            with col_fi2:
                fi_reg = fc.get_feature_importance(top_n=12, stage='reg')
                if fi_reg is not None:
                    fig = px.bar(fi_reg, x='Importance', y='Feature', orientation='h',
                                 title="Stage 2 — Feature Importance (Regressor)",
                                 color='Importance', color_continuous_scale='Oranges')
                    fig.update_layout(height=400, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# ALL ROLES: Generate Forecast (Step 6)
# =============================================================================
if "promo_forecaster" in st.session_state:
    st.markdown("---")
    st.header("🔮 Bước 6: Dự báo tương lai")

    col_f1, col_f2 = st.columns(2)

    with col_f1:
        fc_horizon = st.number_input("Số ngày dự báo", 7, 365, forecast_days, key="forecast_horizon_input")
        # Show which data source will be used
        _has_upload  = st.session_state.get("sku_level_data") is not None
        _has_snap    = st.session_state.get("_model_snapshot_df") is not None
        _snap_ver    = st.session_state.get("_snapshot_loaded_version", "")
        if _has_upload:
            st.caption("📂 Dữ liệu: **Data bạn upload** (ưu tiên)")
        elif _has_snap:
            snap_rows = len(st.session_state["_model_snapshot_df"])
            st.caption(f"📦 Dữ liệu: **Snapshot từ model {_snap_ver}** ({snap_rows:,} rows) — không cần upload")
        else:
            st.caption("⚠️ Chưa có dữ liệu — cần upload hoặc chọn model có snapshot")

        if st.button("📈 Generate Forecast", type="primary"):
            with st.spinner(f"Đang dự báo {fc_horizon} ngày tới..."):
                try:
                    fc = st.session_state.promo_forecaster
                    df_src = (
                        st.session_state.get('sku_level_data')
                        or st.session_state.get('_model_snapshot_df')
                        or train_data
                    )

                    if df_src is None:
                        st.error("❌ Không có dữ liệu lịch sử để làm cơ sở dự báo. "
                                 "Vui lòng chọn model đã train (có snapshot) hoặc upload dữ liệu tại trang Data Upload.")
                        st.stop()

                    forecast_df = fc.forecast_future(df_src, horizon_days=int(fc_horizon))
                    st.session_state.forecasts = forecast_df
                    st.session_state.forecast_horizon = int(fc_horizon)

                    audit('generate_forecast',
                          f'{fc_horizon} days, version {st.session_state.get("active_model_version","?")}')
                    st.success(f"✅ Đã dự báo {fc_horizon} ngày!")
                except Exception as e:
                    st.error(f"❌ Lỗi dự báo: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())

    with col_f2:
        fc_df = st.session_state.get("forecasts")
        if fc_df is not None and isinstance(fc_df, pd.DataFrame) and len(fc_df) > 0:
            units_col = 'Predicted_Units' if 'Predicted_Units' in fc_df.columns else 'Predicted_Sales'
            sales_col = 'Predicted_Sales' if 'Predicted_Sales' in fc_df.columns else units_col
            total_units = fc_df[units_col].sum()
            total_sales = fc_df[sales_col].sum()
            peak_idx = fc_df[units_col].idxmax()
            peak_date = fc_df.loc[peak_idx, 'Date']
            promo_days = int((fc_df['Promo_SKUs'] > 0).sum()) if 'Promo_SKUs' in fc_df.columns else 0
            st.write("**Tóm tắt dự báo:**")
            st.write(f"- Tổng units dự báo: **{total_units:,.0f}**")
            st.write(f"- Doanh thu ước tính: **${total_sales:,.0f}**")
            st.write(f"- Ngày nhu cầu cao nhất: **{pd.Timestamp(peak_date).strftime('%Y-%m-%d')}**")
            st.write(f"- Ngày có promotional SKUs: **{promo_days}**")

    fc_df = st.session_state.get("forecasts")
    if fc_df is not None and isinstance(fc_df, pd.DataFrame) and len(fc_df) > 0:
        fig = go.Figure()

        df_src = st.session_state.get('sku_level_data') or train_data
        if df_src is not None and 'date' in df_src.columns and 'units_sold' in df_src.columns:
            hist = df_src.groupby('date')['units_sold'].sum().reset_index().tail(60)
            fig.add_trace(go.Scatter(
                x=hist['date'], y=hist['units_sold'],
                mode='lines', name='Lịch sử (units)',
                line=dict(color='steelblue', width=2)
            ))

        y_col = 'Predicted_Units' if 'Predicted_Units' in fc_df.columns else 'Predicted_Sales'
        fig.add_trace(go.Scatter(
            x=fc_df['Date'], y=fc_df[y_col],
            mode='lines', name='Dự báo (units)',
            line=dict(color='orange', width=2, dash='dash')
        ))

        if 'Promo_SKUs' in fc_df.columns:
            promo_fc = fc_df[fc_df['Promo_SKUs'] > 0]
            if len(promo_fc) > 0:
                fig.add_trace(go.Scatter(
                    x=promo_fc['Date'], y=promo_fc[y_col],
                    mode='markers', name='Ngày Promotional',
                    marker=dict(color='red', size=8, symbol='star')
                ))

        _horizon = st.session_state.get("forecast_horizon", forecast_days)
        fig.update_layout(
            title=f"Lịch sử + Dự báo {_horizon} ngày",
            xaxis_title="Ngày", yaxis_title="Units",
            height=450, hovermode='x unified'
        )
        st.plotly_chart(fig, use_container_width=True)

        csv = fc_df.to_csv(index=False)
        st.download_button(
            label="📥 Tải xuống Forecast CSV",
            data=csv,
            file_name=f"forecast_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )

# ── Sidebar ────────────────────────────────────────────────────────────────
# Quick version switcher
_sb_versions = model_registry.list_models()
if _sb_versions:
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔄 Đổi Model Version")
    _sb_src_icon = {"admin_upload": "🔼", "web_train": "🖥️", "web_tune": "🎯"}
    _sb_cur = st.session_state.get("active_model_version", "")
    _sb_options = [m["version"] for m in _sb_versions]
    _sb_labels  = {
        m["version"]: (
            f"{_sb_src_icon.get(m.get('training_source',''), '')} "
            f"{m['version']}"
            + (" ✅" if m["version"] == _sb_cur else "")
        )
        for m in _sb_versions
    }
    _sb_idx = _sb_options.index(_sb_cur) if _sb_cur in _sb_options else 0
    _sb_selected = st.sidebar.selectbox(
        "Version:",
        options=_sb_options,
        format_func=lambda v: _sb_labels[v],
        index=_sb_idx,
        key="sb_version_selector",
        label_visibility="collapsed",
    )
    if _sb_selected != _sb_cur:
        if st.sidebar.button("🔄 Load", key="sb_load_btn", use_container_width=True):
            try:
                _sb_payload = model_registry.load_model(_sb_selected)
                if "promo_forecaster" in _sb_payload:
                    _sb_fc = _sb_payload["promo_forecaster"]
                    st.session_state.promo_forecaster = _sb_fc
                    st.session_state.ml_model = _sb_fc.reg_model
                    st.session_state.cls_model = _sb_fc.cls_model
                    st.session_state.scaler = _sb_fc.reg_scaler
                    st.session_state.feature_names = _sb_fc.feature_cols
                    st.session_state.active_model_version = _sb_selected
                    st.session_state.model_metrics = _sb_payload["metadata"].get("metrics", {})
                    st.session_state.pop("forecasts", None)
                    st.session_state.pop("train_predictions", None)
                    st.session_state.pop("_tune_data", None)
                    audit("switch_model_version", f"Sidebar: loaded {_sb_selected}")
                    st.rerun()
                else:
                    st.sidebar.error("Version này không có PromoForecaster.")
            except Exception as _sb_e:
                st.sidebar.error(f"Lỗi: {_sb_e}")

st.sidebar.markdown("---")
st.sidebar.subheader("ML Model Status")
if "promo_forecaster" in st.session_state:
    fc = st.session_state.promo_forecaster
    ver = st.session_state.get("active_model_version", "")

    # Source badge
    src_label = ""
    if ver:
        try:
            active_meta = next((m for m in model_registry.list_models() if m["version"] == ver), {})
            src = active_meta.get("training_source", "")
            src_label = {"admin_upload": "🔼 Upload", "web_train": "🖥️ Train",
                         "web_tune": "🎯 Tune"}.get(src, "")
        except Exception:
            pass

    st.sidebar.success(f"✅ Model active {src_label}")
    st.sidebar.write(f"**Classifier:** {fc.cls_algorithm}")
    st.sidebar.write(f"**Regressor:** {fc.reg_algorithm}")
    if "model_metrics" in st.session_state:
        m = st.session_state.model_metrics
        st.sidebar.write(f"**F1:** {m.get('cls_f1', 0):.3f}")
        st.sidebar.write(f"**R²:** {m.get('test_r2', 0):.3f}")
    if ver:
        st.sidebar.write(f"**Version:** {ver}")
else:
    st.sidebar.warning("⚠️ Model chưa được load")
    if is_admin:
        st.sidebar.info("💡 Upload model hoặc train mới ở trang này.")
    else:
        st.sidebar.info("💡 Liên hệ Admin để upload model.")

if st.session_state.get("forecasts") is not None:
    st.sidebar.success("✅ Forecasts generated")
    _h = st.session_state.get("forecast_horizon", forecast_days)
    st.sidebar.write(f"**Horizon:** {_h} ngày")
else:
    st.sidebar.info("ℹ️ Chưa có dự báo")

total_versions = len(model_registry.list_models())
st.sidebar.write(f"**Saved versions:** {total_versions}")
