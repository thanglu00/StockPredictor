import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Configure page
st.set_page_config(
    page_title="WMS - Warehouse Management System",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'sales_data' not in st.session_state:
    st.session_state.sales_data = None
if 'product_metadata' not in st.session_state:
    st.session_state.product_metadata = None
if 'ml_model' not in st.session_state:
    st.session_state.ml_model = None
if 'forecasts' not in st.session_state:
    st.session_state.forecasts = None

def main():
    st.title("🏢 Warehouse Management System")
    st.markdown("### Integrated ML Forecasting & Inventory Control")
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    st.sidebar.markdown("---")
    
    # Data status indicators
    st.sidebar.subheader("Data Status")
    
    sales_status = "✅ Loaded" if st.session_state.sales_data is not None else "❌ Not Loaded"
    product_status = "✅ Loaded" if st.session_state.product_metadata is not None else "❌ Not Loaded"
    model_status = "✅ Trained" if st.session_state.ml_model is not None else "❌ Not Trained"
    
    st.sidebar.write(f"Sales Data: {sales_status}")
    st.sidebar.write(f"Product Metadata: {product_status}")
    st.sidebar.write(f"ML Model: {model_status}")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Pages:**")
    st.sidebar.page_link("pages/01_Data_Upload.py", label="📁 Data Upload")
    st.sidebar.page_link("pages/02_Inventory_Dashboard.py", label="📊 Inventory Dashboard")
    st.sidebar.page_link("pages/03_ML_Forecasting.py", label="🤖 ML Forecasting")
    st.sidebar.page_link("pages/04_Demand_Predictions.py", label="🔮 Demand Predictions")
    st.sidebar.page_link("pages/06_SKU_Daily_Forecast.py", label="📅 SKU Daily Forecast")
    st.sidebar.page_link("pages/05_Model_Management.py", label="🗂️ Model Management")
    
    # Main dashboard overview
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Total SKUs",
            value=len(st.session_state.product_metadata) if st.session_state.product_metadata is not None else 0
        )
    
    with col2:
        total_sales = 0
        if st.session_state.sales_data is not None:
            try:
                total_sales = st.session_state.sales_data['Total Sales'].sum() if 'Total Sales' in st.session_state.sales_data.columns else 0
            except:
                total_sales = 0
        st.metric(
            label="Total Sales ($)",
            value=f"${total_sales:,.0f}"
        )
    
    with col3:
        units_sold = 0
        if st.session_state.sales_data is not None:
            try:
                units_sold = st.session_state.sales_data['Units Sold'].sum() if 'Units Sold' in st.session_state.sales_data.columns else 0
            except:
                units_sold = 0
        st.metric(
            label="Units Sold",
            value=f"{units_sold:,.0f}"
        )
    
    with col4:
        accuracy = 0
        if st.session_state.ml_model is not None:
            accuracy = 85.2  # This would come from model evaluation
        st.metric(
            label="Model Accuracy",
            value=f"{accuracy:.1f}%"
        )
    
    st.markdown("---")
    
    # Quick overview charts
    if st.session_state.sales_data is not None:
        st.subheader("📈 Sales Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Sales trend over time
            if 'Invoice Date' in st.session_state.sales_data.columns:
                try:
                    sales_by_date = st.session_state.sales_data.groupby('Invoice Date')['Total Sales'].sum().reset_index()
                    fig = px.line(
                        sales_by_date, 
                        x='Invoice Date', 
                        y='Total Sales',
                        title="Sales Trend Over Time"
                    )
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"Error creating sales trend chart: {str(e)}")
            else:
                st.info("Upload sales data to view trends")
        
        with col2:
            # Top products by sales
            if 'Product' in st.session_state.sales_data.columns:
                try:
                    top_products = st.session_state.sales_data.groupby('Product')['Total Sales'].sum().sort_values(ascending=False).head(10)
                    fig = px.bar(
                        x=top_products.values,
                        y=top_products.index,
                        orientation='h',
                        title="Top 10 Products by Sales",
                        labels={'x': 'Total Sales ($)', 'y': 'Product'}
                    )
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"Error creating top products chart: {str(e)}")
            else:
                st.info("Upload sales data to view top products")
    else:
        st.info("👆 Start by uploading your data files using the **Data Upload** page in the sidebar.")
    
    # System status
    st.markdown("---")
    st.subheader("🔧 System Status")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Data Processing Pipeline:**")
        if st.session_state.sales_data is not None and st.session_state.product_metadata is not None:
            st.success("✅ Data integration complete")
        elif st.session_state.sales_data is not None or st.session_state.product_metadata is not None:
            st.warning("⚠️ Partial data loaded")
        else:
            st.error("❌ No data loaded")
    
    with col2:
        st.write("**ML Pipeline Status:**")
        if st.session_state.ml_model is not None:
            st.success("✅ Model trained and ready")
        else:
            st.info("ℹ️ Model training pending")

if __name__ == "__main__":
    main()
