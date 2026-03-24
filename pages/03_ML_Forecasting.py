import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import LabelEncoder
from utils.ml_models import PromoForecaster
from utils.data_processor import DataProcessor
from utils import model_registry
from utils.auth import require_login, require_role, audit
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

st.title("🤖 ML Forecasting — Two-Stage Promotional Pipeline")
st.markdown(
    "Pipeline 2-stage theo NB2: **Stage 1** phân loại promotional, "
    "**Stage 2** dự báo số lượng SKU trong kỳ khuyến mãi."
)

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
            st.info(f"ℹ️ Đã tải model **{active_version}** từ registry.")
    except Exception:
        pass

dp = DataProcessor()

# =============================================================================
# STEP 0: DATA EXPLOSION STATUS
# =============================================================================
st.markdown("---")
st.header("📦 Bước 0: Dữ liệu SKU-Level (NB1)")

has_product = "product_metadata" in st.session_state and st.session_state.product_metadata is not None
has_sku_data = "sku_level_data" in st.session_state and st.session_state.sku_level_data is not None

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

# =============================================================================
# STEP 1: FEATURE ENGINEERING PREVIEW
# =============================================================================
st.markdown("---")
st.header("🔧 Bước 1: Feature Engineering")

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

    # Promotional flags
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
                except:
                    continue
    return df

# Use SKU-level data if available, else fallback
if has_sku_data:
    train_data = st.session_state.sku_level_data.copy()
    data_source = "SKU-level (NB1 explosion)"
else:
    train_data = prepare_training_data_from_sales(st.session_state.sales_data)
    data_source = "Sales data gốc (không có explosion)"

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

    # Promotional distribution
    if 'is_promotional' in train_data.columns and 'date' in train_data.columns:
        daily_promo = train_data.groupby(['date', 'is_promotional']).size().reset_index(name='count')
        promo_timeline = train_data.groupby('date')['is_promotional'].mean().reset_index()
        fig = px.area(promo_timeline, x='date', y='is_promotional',
                      title="Tỷ lệ Promotional theo thời gian",
                      labels={'is_promotional': 'Tỷ lệ promotional', 'date': 'Ngày'})
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# STEP 2: MODEL CONFIGURATION
# =============================================================================
st.markdown("---")
st.header("⚙️ Bước 2: Cấu hình Pipeline")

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

# =============================================================================
# STEP 3: TRAINING
# =============================================================================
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

            # ── Build feature matrix ──
            progress_bar = st.progress(0, "Đang chuẩn bị feature matrix...")
            X, y_cls, y_reg = forecaster.build_feature_matrix(df_train, fit_encoders=True)

            if y_cls is None or len(np.unique(y_cls)) < 2:
                st.warning("⚠️ Chỉ có 1 class trong is_promotional. Kiểm tra lại dữ liệu promotional.")
                if y_cls is not None:
                    st.write(f"Phân phối: {np.bincount(y_cls)}")

            progress_bar.progress(20, "Đang temporal split...")

            # ── Temporal split ──
            train_df, val_df, test_df = forecaster.temporal_split(df_train, train_ratio, val_ratio)

            st.write(f"**Temporal Split:**")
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

            # ── Prepare split matrices ──
            X_tr, y_cls_tr, y_reg_tr = forecaster.build_feature_matrix(train_df, fit_encoders=True)
            X_v, y_cls_v, y_reg_v = forecaster.build_feature_matrix(val_df, fit_encoders=False)
            X_te, y_cls_te, y_reg_te = forecaster.build_feature_matrix(test_df, fit_encoders=False)

            progress_bar.progress(35, "Stage 1: Training classifier...")

            # ── Stage 1: Classification ──
            if compare_all:
                st.subheader("Stage 1 — So sánh Classifiers")
                cls_compare_df = forecaster.compare_classifiers(X_tr, y_cls_tr, X_v, y_cls_v)
                st.dataframe(cls_compare_df, use_container_width=True)
                best_cls_algo = cls_compare_df.iloc[0]['Model']
                st.success(f"✅ Best classifier: **{best_cls_algo}** (F1={cls_compare_df.iloc[0]['f1']:.4f})")
            else:
                cls_metrics, _ = forecaster.train_stage1(X_tr, y_cls_tr, X_v, y_cls_v, cls_algo)

            cls_metrics = forecaster.cls_metrics

            progress_bar.progress(60, "Stage 2: Training regressor...")

            # ── Stage 2: Regression (on promotional subset only) ──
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

            # ── Test set evaluation ──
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

            # Combine metrics
            combined_metrics = forecaster.get_combined_metrics()
            combined_metrics.update({
                'test_cls_f1': test_cls_metrics.get('f1', 0),
                'test_cls_accuracy': test_cls_metrics.get('accuracy', 0),
                'test_reg_r2': test_reg_metrics.get('r2', 0),
                'test_reg_mae': test_reg_metrics.get('mae', 0),
            })

            progress_bar.progress(90, "Lưu model vào registry...")

            # ── Save to registry ──
            data_info = {
                "n_rows": int(len(df_train)),
                "n_skus": int(df_train['sku_id'].nunique()) if 'sku_id' in df_train.columns else 0,
                "n_features": int(len(forecaster.feature_cols)),
                "date_range": date_range,
                "data_source": data_source,
                "approach": "Two-stage promotional forecasting",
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
            )

            # ── Session state ──
            st.session_state.promo_forecaster = forecaster
            st.session_state.ml_model = forecaster.reg_model
            st.session_state.cls_model = forecaster.cls_model
            st.session_state.scaler = forecaster.reg_scaler
            st.session_state.feature_names = forecaster.feature_cols
            st.session_state.model_metrics = combined_metrics
            st.session_state.active_model_version = version
            st.session_state.sku_level_data = df_train

            # Save split matrices for auto-tune step
            st.session_state._tune_data = {
                'X_tr': X_tr, 'y_cls_tr': y_cls_tr, 'y_reg_tr': y_reg_tr,
                'X_v':  X_v,  'y_cls_v':  y_cls_v,  'y_reg_v':  y_reg_v,
                'X_tr_promo': X_tr_promo, 'y_reg_tr_promo': y_reg_tr_promo,
                'X_v_promo':  X_v_promo,  'y_reg_v_promo':  y_reg_v_promo,
            }

            # Stage predictions for vis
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
            st.success(f"✅ Pipeline trained & saved as **{version}**!")

        except Exception as e:
            st.error(f"❌ Lỗi training: {str(e)}")
            import traceback
            st.code(traceback.format_exc())

# =============================================================================
# STEP 4: AUTO-TUNE (Temporal-aware RandomizedSearch)
# =============================================================================
if "promo_forecaster" in st.session_state and "_tune_data" in st.session_state:
    st.markdown("---")
    st.header("🎯 Bước 4: Auto-Tune Hyperparameters")
    st.markdown(
        "Tìm tự động bộ siêu tham số tốt nhất bằng **Temporal-aware RandomizedSearch** "
        "(dùng đúng train/val split theo thời gian, không dùng cross-validation ngẫu nhiên)."
    )

    fc_cur: "PromoForecaster" = st.session_state.promo_forecaster
    td = st.session_state._tune_data

    col_t1, col_t2, col_t3 = st.columns(3)
    with col_t1:
        tune_target = st.selectbox(
            "Tune stage nào?",
            ["Cả hai (Stage 1 + Stage 2)", "Stage 1 — Classifier", "Stage 2 — Regressor"],
        )
    with col_t2:
        n_iter = st.slider("Số lần thử (iterations)", min_value=5, max_value=50, value=20, step=5,
                           help="Mỗi iteration = 1 bộ tham số ngẫu nhiên. Nhiều hơn = chính xác hơn nhưng chậm hơn.")
    with col_t3:
        st.markdown("**Thuật toán đang dùng:**")
        st.write(f"- Stage 1: `{fc_cur.cls_algorithm}`")
        st.write(f"- Stage 2: `{fc_cur.reg_algorithm}`")

    # Check if algorithm has a search space
    has_cls_space = fc_cur.cls_algorithm in PromoForecaster._TUNE_SPACES_CLS
    has_reg_space = fc_cur.reg_algorithm in PromoForecaster._TUNE_SPACES_REG
    if not has_cls_space and not has_reg_space:
        st.warning("⚠️ Thuật toán hiện tại chưa có search space cho auto-tune. "
                   "Chọn RF / XGBoost / LightGBM / CatBoost / GBM / Extra Trees.")
    else:
        if st.button("🔍 Bắt đầu Auto-Tune", type="primary"):
            tune_log = {}

            # ── Stage 1 Tuning ──────────────────────────────────────────
            do_cls = tune_target in ["Cả hai (Stage 1 + Stage 2)", "Stage 1 — Classifier"]
            if do_cls and has_cls_space:
                st.subheader("🔧 Tuning Stage 1 — Classifier")
                cls_before = fc_cur.cls_metrics.get('f1', 0)
                prog_cls = st.progress(0, f"Stage 1 — Đang thử 0/{n_iter} combinations...")

                completed = [0]
                def cls_progress_cb(done, total):
                    completed[0] = done
                    prog_cls.progress(done / total, f"Stage 1 — {done}/{total} combinations...")

                best_cls_params, cls_tune_df = fc_cur.tune_stage1(
                    td['X_tr'], td['y_cls_tr'],
                    td['X_v'],  td['y_cls_v'],
                    algorithm=fc_cur.cls_algorithm,
                    n_iter=n_iter,
                    progress_cb=cls_progress_cb,
                )
                prog_cls.progress(1.0, "Stage 1 — Hoàn tất!")
                cls_after = fc_cur.cls_metrics.get('f1', 0)
                tune_log['cls'] = {'before': cls_before, 'after': cls_after, 'params': best_cls_params}

                col_cb, col_ca = st.columns(2)
                with col_cb:
                    st.metric("F1 trước khi tune", f"{cls_before:.4f}")
                with col_ca:
                    delta = cls_after - cls_before
                    st.metric("F1 sau khi tune", f"{cls_after:.4f}",
                              delta=f"{delta:+.4f}", delta_color="normal")

                if best_cls_params:
                    st.write("**Best params tìm được:**")
                    st.json(best_cls_params)

                if len(cls_tune_df) > 0:
                    with st.expander("📋 Chi tiết tất cả iterations (Stage 1)"):
                        param_cols = [c for c in cls_tune_df.columns if c.startswith('param_')]
                        show_cols  = ['Iteration', 'F1', 'Accuracy', 'Precision', 'Recall', 'AUC'] + param_cols
                        show_cols  = [c for c in show_cols if c in cls_tune_df.columns]
                        st.dataframe(cls_tune_df[show_cols], use_container_width=True, hide_index=True)

            # ── Stage 2 Tuning ──────────────────────────────────────────
            do_reg = tune_target in ["Cả hai (Stage 1 + Stage 2)", "Stage 2 — Regressor"]
            if do_reg and has_reg_space:
                st.subheader("🔧 Tuning Stage 2 — Regressor")
                reg_before = fc_cur.reg_metrics.get('r2', 0)

                if len(td['X_tr_promo']) == 0:
                    st.warning("⚠️ Không có promotional records để tune Stage 2.")
                else:
                    prog_reg = st.progress(0, f"Stage 2 — Đang thử 0/{n_iter} combinations...")

                    def reg_progress_cb(done, total):
                        prog_reg.progress(done / total, f"Stage 2 — {done}/{total} combinations...")

                    best_reg_params, reg_tune_df = fc_cur.tune_stage2(
                        td['X_tr_promo'], td['y_reg_tr_promo'],
                        td['X_v_promo'],  td['y_reg_v_promo'],
                        algorithm=fc_cur.reg_algorithm,
                        n_iter=n_iter,
                        progress_cb=reg_progress_cb,
                    )
                    prog_reg.progress(1.0, "Stage 2 — Hoàn tất!")
                    reg_after = fc_cur.reg_metrics.get('r2', 0)
                    tune_log['reg'] = {'before': reg_before, 'after': reg_after, 'params': best_reg_params}

                    col_rb, col_ra = st.columns(2)
                    with col_rb:
                        st.metric("R² trước khi tune", f"{reg_before:.4f}")
                    with col_ra:
                        delta = reg_after - reg_before
                        st.metric("R² sau khi tune", f"{reg_after:.4f}",
                                  delta=f"{delta:+.4f}", delta_color="normal")

                    if best_reg_params:
                        st.write("**Best params tìm được:**")
                        st.json(best_reg_params)

                    if len(reg_tune_df) > 0:
                        with st.expander("📋 Chi tiết tất cả iterations (Stage 2)"):
                            param_cols = [c for c in reg_tune_df.columns if c.startswith('param_')]
                            show_cols  = ['Iteration', 'R2', 'MAE', 'RMSE', 'MAPE'] + param_cols
                            show_cols  = [c for c in show_cols if c in reg_tune_df.columns]
                            st.dataframe(reg_tune_df[show_cols], use_container_width=True, hide_index=True)

            # ── Update session state with tuned model ───────────────────
            st.session_state.promo_forecaster = fc_cur
            st.session_state.ml_model = fc_cur.reg_model
            st.session_state.cls_model = fc_cur.cls_model

            # Update metrics in session state
            mm = st.session_state.model_metrics
            mm['cls_f1']    = fc_cur.cls_metrics.get('f1', mm.get('cls_f1', 0))
            mm['reg_r2']    = fc_cur.reg_metrics.get('r2', mm.get('reg_r2', 0))
            st.session_state.model_metrics = mm

            st.success("✅ Auto-tune hoàn tất! Model đã được cập nhật trong session. "
                       "Chạy lại Forecast để sinh dự báo mới với model đã tune.")

# =============================================================================
# STEP 5: MODEL PERFORMANCE
# =============================================================================
if "promo_forecaster" in st.session_state and "model_metrics" in st.session_state:
    st.markdown("---")
    st.header("📊 Bước 5: Kết quả Đánh giá")

    metrics = st.session_state.model_metrics
    ver = st.session_state.get("active_model_version", "")
    if ver:
        st.caption(f"Version: **{ver}** | "
                   f"Classifier: {st.session_state.promo_forecaster.cls_algorithm} | "
                   f"Regressor: {st.session_state.promo_forecaster.reg_algorithm}")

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

                # Business impact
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
                    xaxis_title="Actual units_sold",
                    yaxis_title="Predicted units_sold",
                    height=420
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
# STEP 6: GENERATE FORECASTS
# =============================================================================
if "promo_forecaster" in st.session_state:
    st.markdown("---")
    st.header("🔮 Bước 6: Dự báo tương lai")

    col_f1, col_f2 = st.columns(2)

    with col_f1:
        if st.button("📈 Generate Forecast", type="primary"):
            with st.spinner(f"Đang dự báo {forecast_days} ngày tới..."):
                try:
                    fc = st.session_state.promo_forecaster
                    df_src = st.session_state.get('sku_level_data', train_data)

                    forecast_df = fc.forecast_future(df_src, horizon_days=forecast_days)
                    st.session_state.forecasts = forecast_df

                    audit('generate_forecast',
                          f'{forecast_days} days, version {st.session_state.get("active_model_version","?")}')
                    st.success(f"✅ Đã dự báo {forecast_days} ngày!")
                except Exception as e:
                    st.error(f"❌ Lỗi dự báo: {str(e)}")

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

        # Historical
        df_src = st.session_state.get('sku_level_data', train_data)
        if 'date' in df_src.columns and 'units_sold' in df_src.columns:
            hist = df_src.groupby('date')['units_sold'].sum().reset_index().tail(60)
            fig.add_trace(go.Scatter(
                x=hist['date'], y=hist['units_sold'],
                mode='lines', name='Lịch sử (units)',
                line=dict(color='steelblue', width=2)
            ))

        # Forecast
        y_col = 'Predicted_Units' if 'Predicted_Units' in fc_df.columns else 'Predicted_Sales'
        fig.add_trace(go.Scatter(
            x=fc_df['Date'], y=fc_df[y_col],
            mode='lines', name='Dự báo (units)',
            line=dict(color='orange', width=2, dash='dash')
        ))

        # Promotional markers
        if 'Promo_SKUs' in fc_df.columns:
            promo_fc = fc_df[fc_df['Promo_SKUs'] > 0]
            if len(promo_fc) > 0:
                fig.add_trace(go.Scatter(
                    x=promo_fc['Date'], y=promo_fc[y_col],
                    mode='markers', name='Ngày Promotional',
                    marker=dict(color='red', size=8, symbol='star')
                ))

        fig.update_layout(
            title=f"Lịch sử + Dự báo {forecast_days} ngày",
            xaxis_title="Ngày", yaxis_title="Units",
            height=450, hovermode='x unified'
        )
        st.plotly_chart(fig, use_container_width=True)

        # Export
        csv = fc_df.to_csv(index=False)
        st.download_button(
            label="📥 Tải xuống Forecast CSV",
            data=csv,
            file_name=f"forecast_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )

# ── Sidebar ────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.subheader("ML Model Status")
if "promo_forecaster" in st.session_state:
    fc = st.session_state.promo_forecaster
    st.sidebar.success("✅ Model trained (2-stage)")
    st.sidebar.write(f"**Classifier:** {fc.cls_algorithm}")
    st.sidebar.write(f"**Regressor:** {fc.reg_algorithm}")
    if "model_metrics" in st.session_state:
        m = st.session_state.model_metrics
        st.sidebar.write(f"**F1:** {m.get('cls_f1', 0):.3f}")
        st.sidebar.write(f"**R²:** {m.get('test_r2', 0):.3f}")
    if ver := st.session_state.get("active_model_version", ""):
        st.sidebar.write(f"**Version:** {ver}")
else:
    st.sidebar.warning("⚠️ Model chưa được train")

if st.session_state.get("forecasts") is not None:
    st.sidebar.success("✅ Forecasts generated")
    st.sidebar.write(f"**Horizon:** {forecast_days} ngày")
else:
    st.sidebar.info("ℹ️ Chưa có dự báo")

total_versions = len(model_registry.list_models())
st.sidebar.write(f"**Saved versions:** {total_versions}")
