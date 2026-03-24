import streamlit as st
import pandas as pd
import numpy as np
from utils.data_processor import DataProcessor
from utils.auth import require_login, require_role, current_user, audit
from utils.onboarding import show_progress_bar
from utils import model_registry
import io

st.set_page_config(page_title="Data Upload - WMS", page_icon="📁", layout="wide")
if not require_login(): st.stop()
if not require_role(["analyst", "admin"]): st.stop()
show_progress_bar()

is_admin = current_user().get("role") == "admin"

st.title("📁 Tải dữ liệu & Tiền xử lý")
st.markdown("Upload file dữ liệu bán hàng và thông tin sản phẩm để bắt đầu phân tích.")

data_processor = DataProcessor()

# =============================================================================
# SECTION 1: File Upload
# =============================================================================
st.header("1. Upload Data Files")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Historical Sales Data")
    st.markdown("Upload file **AdidasSalesdata.xlsx**")

    sales_file = st.file_uploader(
        "Chọn file sales data",
        type=['xlsx', 'xls', 'csv'],
        key="sales_upload"
    )

    if sales_file is not None:
        try:
            if sales_file.name.endswith(('.xlsx', '.xls')):
                sales_data = pd.read_excel(sales_file)
            else:
                sales_data = pd.read_csv(sales_file)

            st.success(f"✅ Sales data loaded: {len(sales_data):,} records")
            st.dataframe(sales_data.head(), use_container_width=True)

            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Total Rows", f"{len(sales_data):,}")
            with col_b:
                st.metric("Total Columns", len(sales_data.columns))
            with col_c:
                st.metric("Missing Values", sales_data.isnull().sum().sum())

            st.session_state.sales_data = sales_data

        except Exception as e:
            st.error(f"Lỗi đọc file: {str(e)}")

with col2:
    st.subheader("🏷️ Product Metadata")
    st.markdown("Upload file **adidas_usa.csv**")

    metadata_file = st.file_uploader(
        "Chọn file metadata",
        type=['csv', 'xlsx', 'xls'],
        key="metadata_upload"
    )

    if metadata_file is not None:
        try:
            if metadata_file.name.endswith(('.xlsx', '.xls')):
                metadata = pd.read_excel(metadata_file)
            else:
                metadata = pd.read_csv(metadata_file)

            st.success(f"✅ Product metadata loaded: {len(metadata):,} sản phẩm")
            st.dataframe(metadata.head(), use_container_width=True)

            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Total Products", f"{len(metadata):,}")
            with col_b:
                st.metric("Total Attributes", len(metadata.columns))
            with col_c:
                st.metric("Missing Values", metadata.isnull().sum().sum())

            st.session_state.product_metadata = metadata

        except Exception as e:
            st.error(f"Lỗi đọc file: {str(e)}")

# =============================================================================
# DATA STALENESS CHECK — so sánh data mới với model đang active
# =============================================================================
if st.session_state.get("sales_data") is not None:
    _active_ver = model_registry.get_active_version()
    if _active_ver:
        try:
            _all_metas = model_registry.list_models()
            _active_meta = next((m for m in _all_metas if m["version"] == _active_ver), {})
            _model_fp = _active_meta.get("data_info", {})

            # Only compare if model has fingerprint info
            if _model_fp.get("data_hash"):
                _new_fp = model_registry.compute_data_fingerprint(st.session_state.sales_data)
                _diff   = model_registry.compare_fingerprints(_model_fp, _new_fp)

                st.markdown("---")
                st.subheader("🔍 Kiểm tra Data so với Model Hiện tại")

                if _diff["is_same"]:
                    st.success(
                        f"✅ Data không thay đổi so với lúc train model **{_active_ver}**. "
                        "Không cần retrain."
                    )
                else:
                    _rows_delta = _diff["rows_delta"]
                    _delta_str  = f"+{_rows_delta:,}" if _rows_delta >= 0 else f"{_rows_delta:,}"

                    if _diff["has_new_dates"]:
                        st.warning(
                            f"⚠️ **Phát hiện dữ liệu mới!** Model **{_active_ver}** được train trên "
                            f"data tới `{_model_fp.get('date_max','')}`, "
                            f"nhưng data mới có tới `{_new_fp.get('date_max','')}` "
                            f"({_delta_str} records). **Nên retrain lại model.**"
                        )
                    else:
                        st.info(
                            f"ℹ️ Data thay đổi so với lúc train ({_delta_str} records). "
                            "Có thể là do bạn chỉnh sửa file."
                        )

                    # Show comparison table
                    _cmp_df = pd.DataFrame([
                        {"": "Model đã train", "Rows": _model_fp.get("n_rows", "—"),
                         "Date range": _model_fp.get("date_min", "") + " → " + _model_fp.get("date_max", ""),
                         "Hash": _model_fp.get("data_hash", "")},
                        {"": "Data hiện tại", "Rows": _new_fp["n_rows"],
                         "Date range": _new_fp["date_min"] + " → " + _new_fp["date_max"],
                         "Hash": _new_fp["data_hash"]},
                    ])
                    st.dataframe(_cmp_df, hide_index=True, use_container_width=True)

                    # Merge option (only if snapshot exists)
                    _has_snap = model_registry.has_training_snapshot(_active_ver)
                    if _has_snap:
                        st.markdown("**Tùy chọn Retrain:**")
                        _retrain_mode = st.radio(
                            "Cách xử lý dữ liệu khi retrain:",
                            [
                                "🔄 Retrain chỉ với data mới upload (thay thế hoàn toàn)",
                                "➕ Gộp data mới với snapshot của model cũ rồi retrain",
                            ],
                            key="retrain_mode_radio",
                            help=(
                                "**Thay thế**: Dùng file bạn vừa upload làm toàn bộ training data.\n\n"
                                "**Gộp**: Kết hợp file mới với dữ liệu đã dùng để train model cũ "
                                "→ tập train lớn hơn, tốt khi data mới chỉ là phần bổ sung."
                            ),
                        )
                        st.session_state["_retrain_mode"] = _retrain_mode
                        st.session_state["_active_ver_for_merge"] = _active_ver

                        if "➕ Gộp" in _retrain_mode:
                            if st.button("📦 Load & Gộp data từ snapshot ngay bây giờ",
                                         help="Tải snapshot, merge với data mới, lưu vào session để dùng khi train."):
                                with st.spinner(f"Đang load snapshot của {_active_ver}..."):
                                    try:
                                        _snap_df = model_registry.load_training_snapshot(_active_ver)
                                        _new_df  = st.session_state.sales_data

                                        # Align columns: keep only common columns
                                        _common_cols = [c for c in _snap_df.columns if c in _new_df.columns]
                                        _merged = pd.concat(
                                            [_snap_df[_common_cols], _new_df[_common_cols]],
                                            ignore_index=True
                                        ).drop_duplicates()

                                        st.session_state.sales_data = _merged
                                        st.session_state["_data_is_merged"] = True
                                        st.session_state["_merge_info"] = {
                                            "snapshot_rows": len(_snap_df),
                                            "new_rows": len(_new_df),
                                            "merged_rows": len(_merged),
                                            "from_version": _active_ver,
                                        }
                                        audit("merge_data",
                                              f"Merged snapshot {_active_ver} ({len(_snap_df):,} rows) "
                                              f"+ new ({len(_new_df):,} rows) → {len(_merged):,} rows")
                                        st.success(
                                            f"✅ Gộp thành công! "
                                            f"Snapshot: {len(_snap_df):,} rows + "
                                            f"New: {len(_new_df):,} rows → "
                                            f"Merged: **{len(_merged):,} rows** (đã lưu vào session)."
                                        )
                                        st.rerun()
                                    except Exception as _me:
                                        st.error(f"❌ Lỗi gộp data: {_me}")
                    else:
                        st.info(
                            "💡 Không có snapshot data cho model này (model được upload từ ngoài). "
                            "Bạn chỉ có thể retrain với data mới upload."
                        )

                    if is_admin:
                        st.page_link("pages/03_ML_Forecasting.py",
                                     label="➡️ Sang trang ML Forecasting để Retrain",
                                     icon="🤖")
        except Exception:
            pass

    # Show merge status if active
    if st.session_state.get("_data_is_merged"):
        _mi = st.session_state.get("_merge_info", {})
        st.success(
            f"✅ Data hiện tại là bản **Đã Gộp**: "
            f"{_mi.get('snapshot_rows',0):,} (snapshot {_mi.get('from_version','')}) "
            f"+ {_mi.get('new_rows',0):,} (mới) = **{_mi.get('merged_rows',0):,} rows**"
        )
        if st.button("🔄 Reset về data gốc vừa upload"):
            for k in ["_data_is_merged", "_merge_info", "_retrain_mode", "_active_ver_for_merge"]:
                st.session_state.pop(k, None)
            st.rerun()

# =============================================================================
# SECTION 2: SKU Explosion & Feature Engineering
# =============================================================================
if st.session_state.sales_data is not None and st.session_state.product_metadata is not None:
    st.markdown("---")
    st.header("2. Phân rã SKU & Tích hợp dữ liệu")

    st.info(
        "Bước này sẽ:\n"
        "1. Phân rã các nhóm sản phẩm (6 category groups) thành từng SKU riêng lẻ.\n"
        "2. Phân bổ doanh số theo trọng số (reviews_count) của từng SKU.\n"
        "3. Tạo các đặc trưng cần thiết cho mô hình ML."
    )

    if st.button("🔄 Phân rã SKU & Xử lý dữ liệu", type="primary"):
        with st.spinner("Đang phân rã SKU — có thể mất 30-60 giây..."):
            try:
                sales_raw = st.session_state.sales_data
                meta_raw  = st.session_state.product_metadata

                exploded_df, group_mapping, logs = data_processor.explode_to_sku_level(
                    sales_raw, meta_raw
                )

                with st.expander("📋 Log phân rã SKU", expanded=True):
                    for msg in logs:
                        st.write(msg)

                if exploded_df is None or exploded_df.empty:
                    st.error(
                        "❌ Phân rã SKU thất bại. Có thể do:\n"
                        "- Tên nhóm sản phẩm trong file bán hàng không khớp với mapping.\n"
                        "  Các tên hợp lệ: Men's Street Footwear, Men's Athletic Footwear, "
                        "Women's Street Footwear, Women's Athletic Footwear, Men's Apparel, Women's Apparel\n"
                        "- Cột 'breadcrumbs' không tồn tại trong file product metadata.\n"
                        "- Không có SKU nào thuộc về các danh mục trên."
                    )
                    if group_mapping:
                        diag = {k: len(v) for k, v in group_mapping.items()}
                        st.write("**SKU count per group:**", diag)
                else:
                    sku_level_data = data_processor.engineer_sku_features(
                        exploded_df, sku_df=meta_raw, group_mapping=group_mapping
                    )

                    st.session_state.sku_level_data = sku_level_data
                    st.session_state.processed_data = sku_level_data
                    st.session_state.group_mapping   = group_mapping

                    st.success(
                        f"✅ Hoàn tất! **{len(sku_level_data):,}** SKU records từ "
                        f"**{len(sales_raw):,}** giao dịch gốc."
                    )

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Tổng records", f"{len(sku_level_data):,}")
                    c2.metric("Số cột", sku_level_data.shape[1])
                    c3.metric("Số SKU duy nhất",
                              sku_level_data['sku_id'].nunique()
                              if 'sku_id' in sku_level_data.columns else "N/A")
                    promo_rate = sku_level_data['is_promotional'].mean() if 'is_promotional' in sku_level_data.columns else 0
                    c4.metric("Tỷ lệ promotional", f"{promo_rate:.1%}")

                    st.write("**Preview (10 dòng đầu):**")
                    st.dataframe(sku_level_data.head(10), use_container_width=True)

                    audit("SKU_BREAK", f"Exploded {len(sales_raw):,} → {len(sku_level_data):,} records")

            except Exception as e:
                st.error(f"❌ Lỗi xử lý dữ liệu: {str(e)}")
                import traceback
                st.code(traceback.format_exc())

# =============================================================================
# SECTION 3: Data Validation
# =============================================================================
if st.session_state.get('sku_level_data') is not None:
    st.markdown("---")
    st.header("3. Data Validation")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📋 Column Information")
        processed_data = st.session_state.sku_level_data

        col_info = []
        for col in processed_data.columns:
            col_info.append({
                'Column': col,
                'Type': str(processed_data[col].dtype),
                'Non-Null': processed_data[col].count(),
                'Null %': f"{(processed_data[col].isnull().sum() / len(processed_data) * 100):.1f}%"
            })

        col_df = pd.DataFrame(col_info)
        st.dataframe(col_df, use_container_width=True)

    with col2:
        st.subheader("🔍 Data Summary")

        numeric_data = processed_data.select_dtypes(include=[np.number])
        if len(numeric_data.columns) > 0:
            st.write("**Numeric Columns Summary:**")
            st.dataframe(numeric_data.describe(), use_container_width=True)

        categorical_data = processed_data.select_dtypes(include=['object'])
        if len(categorical_data.columns) > 0:
            st.write("**Categorical Columns:**")
            for col in categorical_data.columns[:5]:
                unique_count = processed_data[col].nunique()
                st.write(f"- {col}: {unique_count} unique values")

# =============================================================================
# SECTION 4: Export
# =============================================================================
if st.session_state.get('sku_level_data') is not None:
    st.markdown("---")
    st.header("4. Export Processed Data")

    col1, col2 = st.columns(2)
    _export_df = st.session_state.sku_level_data

    with col1:
        csv = _export_df.to_csv(index=False)
        st.download_button(
            label="📥 Download SKU Data (CSV)",
            data=csv,
            file_name="sku_level_data.csv",
            mime="text/csv"
        )

    with col2:
        report = [
            "WAREHOUSE DATA PROCESSING REPORT",
            "=" * 40,
            f"Processing Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Total Records: {len(_export_df)}",
            f"Total Features: {len(_export_df.columns)}",
            "",
            "COLUMN SUMMARY:",
            "-" * 20,
        ]
        for col in _export_df.columns:
            null_pct = _export_df[col].isnull().sum() / len(_export_df) * 100
            report.append(f"{col}: {str(_export_df[col].dtype)} ({null_pct:.1f}% null)")
        report_text = "\n".join(report)
        st.download_button(
            label="📥 Download Data Summary Report",
            data=report_text,
            file_name="sku_data_report.txt",
            mime="text/plain"
        )

# =============================================================================
# Sidebar status
# =============================================================================
st.sidebar.markdown("---")
st.sidebar.subheader("Current Status")

if st.session_state.sales_data is not None:
    _sd = st.session_state.sales_data
    st.sidebar.success("✅ Sales data loaded")
    st.sidebar.write(f"**Rows:** {len(_sd):,}")
    if st.session_state.get("_data_is_merged"):
        st.sidebar.info("🔀 Data đã gộp (merged)")
else:
    st.sidebar.error("❌ Sales data not loaded")

if st.session_state.product_metadata is not None:
    st.sidebar.success("✅ Product metadata loaded")
else:
    st.sidebar.error("❌ Product metadata not loaded")

if 'processed_data' in st.session_state:
    st.sidebar.success("✅ Data processed (SKU-level)")
else:
    st.sidebar.warning("⚠️ Data not yet processed")

# Model staleness quick badge
_active_v = model_registry.get_active_version()
if _active_v:
    st.sidebar.markdown("---")
    st.sidebar.subheader("Model Status")
    st.sidebar.write(f"Active: **{_active_v}**")
    if st.session_state.get("sales_data") is not None:
        try:
            _am = next((m for m in model_registry.list_models() if m["version"] == _active_v), {})
            _mfp = _am.get("data_info", {})
            if _mfp.get("data_hash"):
                _cfp = model_registry.compute_data_fingerprint(st.session_state.sales_data)
                if _mfp["data_hash"] == _cfp["data_hash"]:
                    st.sidebar.success("✅ Data khớp với model")
                else:
                    st.sidebar.warning("⚠️ Data thay đổi — nên retrain")
        except Exception:
            pass
