import streamlit as st
import pandas as pd
import numpy as np
from utils.data_processor import DataProcessor
from utils.auth import require_login, require_role, audit
from utils.onboarding import show_progress_bar
import io

st.set_page_config(page_title="Data Upload - WMS", page_icon="📁", layout="wide")
if not require_login(): st.stop()
if not require_role(["analyst", "admin"]): st.stop()
show_progress_bar()

st.title("📁 Tải dữ liệu & Tiền xử lý")
st.markdown("Upload file dữ liệu bán hàng và thông tin sản phẩm để bắt đầu phân tích.")

# Initialize data processor
data_processor = DataProcessor()

# File upload section
st.header("1. Upload Data Files")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Historical Sales Data")
    st.markdown("Upload your **AdidasSalesdata.xlsx** file")
    
    sales_file = st.file_uploader(
        "Choose sales data file",
        type=['xlsx', 'xls', 'csv'],
        key="sales_upload"
    )
    
    if sales_file is not None:
        try:
            # Read the file based on its extension
            if sales_file.name.endswith(('.xlsx', '.xls')):
                sales_data = pd.read_excel(sales_file)
            else:
                sales_data = pd.read_csv(sales_file)
            
            st.success(f"✅ Sales data loaded: {len(sales_data)} records")
            
            # Display data preview
            st.write("**Data Preview:**")
            st.dataframe(sales_data.head(), use_container_width=True)
            
            # Data quality check
            st.write("**Data Quality Check:**")
            col_a, col_b, col_c = st.columns(3)
            
            with col_a:
                st.metric("Total Rows", len(sales_data))
            with col_b:
                st.metric("Total Columns", len(sales_data.columns))
            with col_c:
                missing_values = sales_data.isnull().sum().sum()
                st.metric("Missing Values", missing_values)
            
            # Store in session state
            st.session_state.sales_data = sales_data
            
        except Exception as e:
            st.error(f"Error reading sales data: {str(e)}")

with col2:
    st.subheader("🏷️ Product Metadata")
    st.markdown("Upload your **adidas_usa.csv** file")
    
    metadata_file = st.file_uploader(
        "Choose product metadata file",
        type=['csv', 'xlsx', 'xls'],
        key="metadata_upload"
    )
    
    if metadata_file is not None:
        try:
            # Read the file based on its extension
            if metadata_file.name.endswith(('.xlsx', '.xls')):
                metadata = pd.read_excel(metadata_file)
            else:
                metadata = pd.read_csv(metadata_file)
            
            st.success(f"✅ Product metadata loaded: {len(metadata)} products")
            
            # Display data preview
            st.write("**Data Preview:**")
            st.dataframe(metadata.head(), use_container_width=True)
            
            # Data quality check
            st.write("**Data Quality Check:**")
            col_a, col_b, col_c = st.columns(3)
            
            with col_a:
                st.metric("Total Products", len(metadata))
            with col_b:
                st.metric("Total Attributes", len(metadata.columns))
            with col_c:
                missing_values = metadata.isnull().sum().sum()
                st.metric("Missing Values", missing_values)
            
            # Store in session state
            st.session_state.product_metadata = metadata
            
        except Exception as e:
            st.error(f"Error reading product metadata: {str(e)}")

# Data processing section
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

                # Step 1: SKU explosion
                exploded_df, group_mapping, logs = data_processor.explode_to_sku_level(
                    sales_raw, meta_raw
                )

                # Show explosion logs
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
                    # Fallback: show group mapping diagnostic
                    if group_mapping:
                        diag = {k: len(v) for k, v in group_mapping.items()}
                        st.write("**SKU count per group:**", diag)
                else:
                    # Step 2: Feature engineering
                    sku_level_data = data_processor.engineer_sku_features(
                        exploded_df, sku_df=meta_raw, group_mapping=group_mapping
                    )

                    # Store
                    st.session_state.sku_level_data = sku_level_data
                    st.session_state.processed_data = sku_level_data
                    st.session_state.group_mapping   = group_mapping

                    st.success(
                        f"✅ Hoàn tất! **{len(sku_level_data):,}** SKU records từ "
                        f"**{len(sales_raw):,}** giao dịch gốc."
                    )

                    # KPIs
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

# Data validation section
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
            for col in categorical_data.columns[:5]:  # Show first 5 categorical columns
                unique_count = processed_data[col].nunique()
                st.write(f"- {col}: {unique_count} unique values")

# Export section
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
        report = []
        report.append("WAREHOUSE DATA PROCESSING REPORT")
        report.append("=" * 40)
        report.append(f"Processing Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Total Records: {len(_export_df)}")
        report.append(f"Total Features: {len(_export_df.columns)}")
        report.append("")
        report.append("COLUMN SUMMARY:")
        report.append("-" * 20)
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

# Status summary
st.sidebar.markdown("---")
st.sidebar.subheader("Current Status")
if st.session_state.sales_data is not None:
    st.sidebar.success("✅ Sales data loaded")
else:
    st.sidebar.error("❌ Sales data not loaded")

if st.session_state.product_metadata is not None:
    st.sidebar.success("✅ Product metadata loaded")
else:
    st.sidebar.error("❌ Product metadata not loaded")

if 'processed_data' in st.session_state:
    st.sidebar.success("✅ Data processed and integrated")
else:
    st.sidebar.warning("⚠️ Data not yet processed")
