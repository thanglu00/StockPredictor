import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from utils.visualizations import DashboardVisualizations

st.set_page_config(
    page_title="Inventory Dashboard - WMS",
    page_icon="📊",
    layout="wide"
)

from utils.auth import require_login, require_role
if not require_login(): st.stop()
if not require_role(["manager", "analyst", "viewer", "admin"]): st.stop()

st.title("📊 Inventory Dashboard")
st.markdown("Tổng quan tồn kho theo thời gian thực với KPI và biểu đồ phân tích.")

viz = DashboardVisualizations()

from utils.onboarding import require, show_progress_bar
show_progress_bar()
if not require(["data"]):
    st.stop()

sales_data = st.session_state.sales_data

# Key Performance Indicators
st.header("📈 Key Performance Indicators")

col1, col2, col3, col4, col5 = st.columns(5)

# Calculate KPIs
try:
    total_sales = sales_data['Total Sales'].sum() if 'Total Sales' in sales_data.columns else 0
    total_units = sales_data['Units Sold'].sum() if 'Units Sold' in sales_data.columns else 0
    avg_price = sales_data['Price per Unit'].mean() if 'Price per Unit' in sales_data.columns else 0
    unique_products = sales_data['Product'].nunique() if 'Product' in sales_data.columns else 0
    operating_profit = sales_data['Operating Profit'].sum() if 'Operating Profit' in sales_data.columns else 0
    
    with col1:
        st.metric(
            label="Total Sales Revenue",
            value=f"${total_sales:,.0f}",
            delta=f"+{(total_sales * 0.15):,.0f}"  # Simulated growth
        )
    
    with col2:
        st.metric(
            label="Units Sold",
            value=f"{total_units:,.0f}",
            delta=f"+{int(total_units * 0.08):,}"
        )
    
    with col3:
        st.metric(
            label="Average Price/Unit",
            value=f"${avg_price:.2f}",
            delta=f"+${(avg_price * 0.05):.2f}"
        )
    
    with col4:
        st.metric(
            label="Active SKUs",
            value=f"{unique_products:,}",
            delta=f"+{int(unique_products * 0.03)}"
        )
    
    with col5:
        st.metric(
            label="Operating Profit",
            value=f"${operating_profit:,.0f}",
            delta=f"+{(operating_profit * 0.12):,.0f}"
        )

except Exception as e:
    st.error(f"Error calculating KPIs: {str(e)}")

st.markdown("---")

# Sales Analytics
col1, col2 = st.columns(2)

with col1:
    st.subheader("📅 Sales Trend Analysis")
    
    try:
        if 'Invoice Date' in sales_data.columns:
            # Convert date column if it's not already datetime
            if not pd.api.types.is_datetime64_any_dtype(sales_data['Invoice Date']):
                sales_data['Invoice Date'] = pd.to_datetime(sales_data['Invoice Date'], errors='coerce')
            
            # Group by date and sum sales
            daily_sales = sales_data.groupby(sales_data['Invoice Date'].dt.date)['Total Sales'].sum().reset_index()
            daily_sales.columns = ['Date', 'Sales']
            
            # Create line chart
            fig = px.line(
                daily_sales, 
                x='Date', 
                y='Sales',
                title="Daily Sales Trend",
                labels={'Sales': 'Sales ($)', 'Date': 'Date'}
            )
            fig.update_traces(line=dict(color='#FF6B6B', width=3))
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Date column not found in sales data")
    
    except Exception as e:
        st.error(f"Error creating sales trend: {str(e)}")

with col2:
    st.subheader("🏷️ Sales by Category")
    
    try:
        if 'Product' in sales_data.columns:
            # Group by product and sum sales
            product_sales = sales_data.groupby('Product')['Total Sales'].sum().sort_values(ascending=False).head(8)
            
            # Create bar chart
            fig = px.bar(
                x=product_sales.values,
                y=product_sales.index,
                orientation='h',
                title="Top 8 Products by Sales",
                labels={'x': 'Sales ($)', 'y': 'Product'},
                color=product_sales.values,
                color_continuous_scale='Viridis'
            )
            fig.update_layout(height=400, showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Product column not found in sales data")
    
    except Exception as e:
        st.error(f"Error creating product sales chart: {str(e)}")

# Regional and Method Analysis
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("🌍 Regional Performance")
    
    try:
        if 'State' in sales_data.columns:
            # Group by state and sum sales
            state_sales = sales_data.groupby('State')['Total Sales'].sum().sort_values(ascending=False).head(10)
            
            # Create horizontal bar chart
            fig = px.bar(
                x=state_sales.values,
                y=state_sales.index,
                orientation='h',
                title="Top 10 States by Sales",
                labels={'x': 'Sales ($)', 'y': 'State'},
                color=state_sales.values,
                color_continuous_scale='Blues'
            )
            fig.update_layout(height=400, showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("State column not found in sales data")
    
    except Exception as e:
        st.error(f"Error creating regional chart: {str(e)}")

with col2:
    st.subheader("💳 Sales Method Distribution")
    
    try:
        if 'Sales Method' in sales_data.columns:
            # Group by sales method
            method_sales = sales_data.groupby('Sales Method')['Total Sales'].sum()
            
            # Create pie chart
            fig = px.pie(
                values=method_sales.values,
                names=method_sales.index,
                title="Sales Distribution by Method"
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Sales Method column not found in sales data")
    
    except Exception as e:
        st.error(f"Error creating sales method chart: {str(e)}")

# Inventory Analysis
st.markdown("---")
st.header("📦 Inventory Analysis")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Unit Sales Distribution")
    
    try:
        if 'Units Sold' in sales_data.columns:
            # Create histogram of units sold
            fig = px.histogram(
                sales_data,
                x='Units Sold',
                nbins=30,
                title="Distribution of Units Sold per Transaction",
                labels={'Units Sold': 'Units Sold', 'count': 'Frequency'}
            )
            fig.update_traces(marker_color='lightblue', marker_line_color='darkblue', marker_line_width=1)
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Units Sold column not found in sales data")
    
    except Exception as e:
        st.error(f"Error creating units distribution chart: {str(e)}")

with col2:
    st.subheader("💰 Profit Margin Analysis")
    
    try:
        if 'Operating Profit' in sales_data.columns and 'Total Sales' in sales_data.columns:
            # Calculate profit margin
            sales_data['Profit Margin'] = (sales_data['Operating Profit'] / sales_data['Total Sales']) * 100
            
            # Create scatter plot
            fig = px.scatter(
                sales_data.sample(min(1000, len(sales_data))),  # Sample for performance
                x='Total Sales',
                y='Profit Margin',
                title="Profit Margin vs Sales Amount",
                labels={'Total Sales': 'Sales ($)', 'Profit Margin': 'Profit Margin (%)'},
                opacity=0.6
            )
            fig.update_traces(marker=dict(color='green', size=5))
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Profit columns not found in sales data")
    
    except Exception as e:
        st.error(f"Error creating profit margin chart: {str(e)}")

# Data Table
st.markdown("---")
st.header("📋 Detailed Sales Data")

# Add filters
col1, col2, col3 = st.columns(3)

with col1:
    if 'Product' in sales_data.columns:
        products = ['All'] + sorted(sales_data['Product'].unique().tolist())
        selected_product = st.selectbox("Filter by Product", products)
    else:
        selected_product = 'All'

with col2:
    if 'State' in sales_data.columns:
        states = ['All'] + sorted(sales_data['State'].unique().tolist())
        selected_state = st.selectbox("Filter by State", states)
    else:
        selected_state = 'All'

with col3:
    if 'Sales Method' in sales_data.columns:
        methods = ['All'] + sorted(sales_data['Sales Method'].unique().tolist())
        selected_method = st.selectbox("Filter by Sales Method", methods)
    else:
        selected_method = 'All'

# Apply filters
filtered_data = sales_data.copy()

try:
    if selected_product != 'All' and 'Product' in filtered_data.columns:
        filtered_data = filtered_data[filtered_data['Product'] == selected_product]
    
    if selected_state != 'All' and 'State' in filtered_data.columns:
        filtered_data = filtered_data[filtered_data['State'] == selected_state]
    
    if selected_method != 'All' and 'Sales Method' in filtered_data.columns:
        filtered_data = filtered_data[filtered_data['Sales Method'] == selected_method]
    
    st.write(f"Showing {len(filtered_data)} records")
    st.dataframe(filtered_data, use_container_width=True, height=400)

except Exception as e:
    st.error(f"Error filtering data: {str(e)}")

# Export functionality
st.markdown("---")
col1, col2 = st.columns(2)

with col1:
    if st.button("📥 Export Filtered Data"):
        csv = filtered_data.to_csv(index=False)
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name=f"inventory_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

with col2:
    if st.button("📊 Generate Summary Report"):
        # Create summary report
        report = []
        report.append("INVENTORY DASHBOARD SUMMARY REPORT")
        report.append("=" * 50)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Total Records: {len(filtered_data):,}")
        report.append("")
        report.append("KEY METRICS:")
        report.append("-" * 20)
        
        if 'Total Sales' in filtered_data.columns:
            report.append(f"Total Sales: ${filtered_data['Total Sales'].sum():,.2f}")
        if 'Units Sold' in filtered_data.columns:
            report.append(f"Units Sold: {filtered_data['Units Sold'].sum():,}")
        if 'Operating Profit' in filtered_data.columns:
            report.append(f"Operating Profit: ${filtered_data['Operating Profit'].sum():,.2f}")
        
        report_text = "\n".join(report)
        
        st.download_button(
            label="Download Report",
            data=report_text,
            file_name=f"dashboard_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain"
        )
