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
    st.header("2. Data Integration & Processing")
    
    if st.button("🔄 Process & Integrate Data", type="primary"):
        with st.spinner("Processing data..."):
            try:
                # Process the data
                processed_data = data_processor.integrate_data(
                    st.session_state.sales_data, 
                    st.session_state.product_metadata
                )
                
                st.success("✅ Data processing completed successfully!")
                
                # Display processing results
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Integration Results:**")
                    st.write(f"- Matched records: {len(processed_data)}")
                    st.write(f"- Features created: {len(processed_data.columns)}")
                    st.write(f"- Data completeness: {((processed_data.notnull().sum().sum()) / (len(processed_data) * len(processed_data.columns)) * 100):.1f}%")
                
                with col2:
                    st.write("**Data Quality Metrics:**")
                    numeric_cols = processed_data.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        st.write(f"- Numeric columns: {len(numeric_cols)}")
                        st.write(f"- Categorical columns: {len(processed_data.columns) - len(numeric_cols)}")
                        st.write(f"- Average correlation: {processed_data[numeric_cols].corr().mean().mean():.3f}")
                
                # Store processed data
                st.session_state.processed_data = processed_data
                
                # Display sample of processed data
                st.write("**Processed Data Sample:**")
                st.dataframe(processed_data.head(10), use_container_width=True)
                
            except Exception as e:
                st.error(f"Error processing data: {str(e)}")

# Data validation section
if 'processed_data' in st.session_state:
    st.markdown("---")
    st.header("3. Data Validation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Column Information")
        processed_data = st.session_state.processed_data
        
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
if 'processed_data' in st.session_state:
    st.markdown("---")
    st.header("4. Export Processed Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📥 Download Processed Data (CSV)"):
            csv = st.session_state.processed_data.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name="processed_warehouse_data.csv",
                mime="text/csv"
            )
    
    with col2:
        if st.button("📥 Download Data Summary Report"):
            # Create a summary report
            report = []
            report.append("WAREHOUSE DATA PROCESSING REPORT")
            report.append("=" * 40)
            report.append(f"Processing Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
            report.append(f"Total Records: {len(st.session_state.processed_data)}")
            report.append(f"Total Features: {len(st.session_state.processed_data.columns)}")
            report.append("")
            report.append("COLUMN SUMMARY:")
            report.append("-" * 20)
            
            for col in st.session_state.processed_data.columns:
                null_pct = st.session_state.processed_data[col].isnull().sum() / len(st.session_state.processed_data) * 100
                report.append(f"{col}: {str(st.session_state.processed_data[col].dtype)} ({null_pct:.1f}% null)")
            
            report_text = "\n".join(report)
            
            st.download_button(
                label="Download Report",
                data=report_text,
                file_name="data_processing_report.txt",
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
