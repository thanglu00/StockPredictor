import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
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

st.title("🔮 Dự đoán nhu cầu & Quản lý SKU")
st.markdown("Phân tích spike nhu cầu và khuyến nghị xử lý SKU đầu ra.")

from utils.onboarding import require, show_progress_bar
show_progress_bar()
if not require(["data", "model", "forecast"]):
    st.stop()

# Get data
forecasts  = st.session_state.forecasts.copy()
sales_data = st.session_state.sales_data.copy()
forecasts["Date"] = pd.to_datetime(forecasts["Date"])

# Ưu tiên sku_level_data (có mã SKU cụ thể + category_group)
_sku_lvl = st.session_state.get("sku_level_data")
if _sku_lvl is not None and isinstance(_sku_lvl, pd.DataFrame) and len(_sku_lvl) > 0:
    sku_data      = _sku_lvl.copy()
    using_sku_lvl = True
    product_col   = next((c for c in ["sku_id", "sku"] if c in sku_data.columns), None)
    category_col  = next((c for c in ["category_group", "category"] if c in sku_data.columns), None)
    date_col      = next((c for c in ["date", "invoice_date"] if c in sku_data.columns), None)
    units_col     = next((c for c in ["units_sold", "units"] if c in sku_data.columns), None)
    sales_col     = next((c for c in ["total_sales", "sales"] if c in sku_data.columns), None)
else:
    sku_data      = sales_data
    using_sku_lvl = False
    product_col   = next((c for c in ["Product", "product", "SKU", "sku", "Item", "name"] if c in sales_data.columns), None)
    category_col  = next((c for c in ["Product Category", "Category", "Retailer", "category"] if c in sales_data.columns), None)
    date_col      = next((c for c in ["Invoice Date", "invoice_date", "Date", "date"] if c in sales_data.columns), None)
    units_col     = next((c for c in ["Units Sold", "units_sold", "Units", "Quantity"] if c in sales_data.columns), None)
    sales_col     = next((c for c in ["Total Sales", "total_sales", "Sales", "Revenue"] if c in sales_data.columns), None)

# Demand Analysis
st.header("📊 Demand Spike Detection")

# Calculate demand spikes
forecasts['Moving_Avg_7'] = forecasts['Predicted_Sales'].rolling(window=7, center=True).mean()
forecasts['Spike_Threshold'] = forecasts['Moving_Avg_7'] * 1.5  # 50% above moving average
forecasts['Is_Spike'] = forecasts['Predicted_Sales'] > forecasts['Spike_Threshold']
forecasts['Spike_Intensity'] = (forecasts['Predicted_Sales'] / forecasts['Moving_Avg_7'] - 1) * 100

# Display spike summary
col1, col2, col3, col4 = st.columns(4)

with col1:
    spike_days = forecasts['Is_Spike'].sum()
    st.metric("Predicted Spike Days", spike_days)

with col2:
    max_spike = forecasts['Spike_Intensity'].max()
    st.metric("Max Spike Intensity", f"{max_spike:.1f}%")

with col3:
    avg_demand = forecasts['Predicted_Sales'].mean()
    st.metric("Average Daily Demand", f"${avg_demand:,.0f}")

with col4:
    peak_day = forecasts.loc[forecasts['Predicted_Sales'].idxmax(), 'Date']
    st.metric("Peak Demand Date", peak_day.strftime('%m/%d'))

# Spike visualization
st.subheader("🚨 Demand Spike Timeline")

fig = go.Figure()

# Add forecast line
fig.add_trace(go.Scatter(
    x=forecasts['Date'],
    y=forecasts['Predicted_Sales'],
    mode='lines',
    name='Predicted Demand',
    line=dict(color='blue', width=2)
))

# Add moving average
fig.add_trace(go.Scatter(
    x=forecasts['Date'],
    y=forecasts['Moving_Avg_7'],
    mode='lines',
    name='7-Day Moving Average',
    line=dict(color='green', width=1, dash='dot')
))

# Add spike threshold
fig.add_trace(go.Scatter(
    x=forecasts['Date'],
    y=forecasts['Spike_Threshold'],
    mode='lines',
    name='Spike Threshold',
    line=dict(color='red', width=1, dash='dash')
))

# Highlight spike days
spike_data = forecasts[forecasts['Is_Spike']]
if len(spike_data) > 0:
    fig.add_trace(go.Scatter(
        x=spike_data['Date'],
        y=spike_data['Predicted_Sales'],
        mode='markers',
        name='Demand Spikes',
        marker=dict(color='red', size=10, symbol='triangle-up')
    ))

fig.update_layout(
    title="Demand Forecast with Spike Detection",
    xaxis_title="Date",
    yaxis_title="Predicted Sales ($)",
    height=500,
    hovermode='x unified'
)

st.plotly_chart(fig, use_container_width=True)

# SKU Management Recommendations
st.markdown("---")
st.header("📦 SKU Management Recommendations")

# Generate SKU-level recommendations
col1, col2 = st.columns(2)

with col1:
    sku_label = "Mã SKU cụ thể" if using_sku_lvl else "Nhóm sản phẩm"
    st.subheader(f"🔥 High-Priority {sku_label}s")

    if not using_sku_lvl:
        st.caption("⚠️ Chưa có sku_level_data — đang hiển thị theo nhóm category. Phân rã SKU ở trang Data Upload để thấy mã SKU cụ thể.")

    try:
        if product_col:
            agg_d = {}
            if units_col and units_col in sku_data.columns:
                agg_d[units_col] = ['sum', 'mean', 'std']
            if sales_col and sales_col in sku_data.columns:
                agg_d[sales_col] = 'sum'

            grp_cols = [product_col] + ([category_col] if category_col and using_sku_lvl else [])

            if agg_d:
                sku_performance = sku_data.groupby(grp_cols).agg(agg_d).round(2)
                sku_performance.columns = ['_'.join(c) if isinstance(c, tuple) else c
                                           for c in sku_performance.columns]
                sku_performance = sku_performance.reset_index()

                u_sum_c  = f"{units_col}_sum"  if units_col else None
                u_mean_c = f"{units_col}_mean" if units_col else None
                u_std_c  = f"{units_col}_std"  if units_col else None
                s_sum_c  = f"{sales_col}_sum"  if sales_col else None

                if u_sum_c and u_sum_c in sku_performance.columns:
                    sku_performance['Volatility'] = (
                        sku_performance[u_std_c] / sku_performance[u_mean_c].replace(0, 1)
                    ).fillna(0) if u_std_c in sku_performance.columns else 0
                    sku_performance['Priority_Score'] = (
                        sku_performance[u_sum_c] * 0.6 +
                        (sku_performance[s_sum_c] * 0.2 if s_sum_c and s_sum_c in sku_performance.columns else 0) +
                        sku_performance['Volatility'] * 1000 * 0.2
                    )
                else:
                    sku_performance['Priority_Score'] = 1

                top_skus = sku_performance.nlargest(10, 'Priority_Score')

                for _, row in top_skus.iterrows():
                    with st.container():
                        header = f"**{row[product_col]}**"
                        if category_col and category_col in row.index:
                            header += f"  `{row[category_col]}`"
                        st.write(header)
                        col_a, col_b, col_c = st.columns(3)
                        with col_a:
                            if u_sum_c and u_sum_c in row:
                                st.write(f"Units: {row[u_sum_c]:,.1f}")
                        with col_b:
                            if s_sum_c and s_sum_c in row:
                                st.write(f"Sales: ${row[s_sum_c]:,.0f}")
                        with col_c:
                            st.write(f"Priority: {row['Priority_Score']:.0f}")
                        st.markdown("---")
        else:
            st.info("Không tìm thấy cột SKU/sản phẩm.")
    except Exception as e:
        st.error(f"Error calculating SKU priorities: {str(e)}")
    
    with col2:
        st.subheader("📈 Inventory Actions")
        
        # Generate action recommendations based on forecasts
        spike_dates = forecasts[forecasts['Is_Spike']]['Date'].tolist()
        
        if len(spike_dates) > 0:
            st.write("**Upcoming Demand Spikes:**")
            today_ts = pd.Timestamp(datetime.now().date())
            for i, date in enumerate(spike_dates[:5]):  # Show first 5 spikes
                date_ts = pd.Timestamp(date)
                days_ahead = (date_ts - today_ts).days
                spike_intensity = forecasts[forecasts['Date'] == date_ts]['Spike_Intensity'].iloc[0]
                
                if days_ahead > 0:
                    st.warning(f"📅 **{date.strftime('%m/%d/%Y')}** ({days_ahead} days ahead)")
                    st.write(f"   Spike intensity: +{spike_intensity:.1f}%")
                    
                    if days_ahead <= 7:
                        st.write("   🚨 **Action Required:** Increase stock levels")
                    elif days_ahead <= 14:
                        st.write("   ⚠️ **Action Suggested:** Prepare inventory")
                    else:
                        st.write("   ℹ️ **Monitor:** Plan ahead")
                    
                    st.markdown("---")
        else:
            st.info("No significant demand spikes predicted in the forecast period.")

# Inventory Optimization
st.markdown("---")
st.header("🎯 Inventory Optimization")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Safety Stock Calculator")
    
    # Safety stock calculation parameters
    service_level = st.slider("Target Service Level (%)", 90, 99, 95) / 100
    lead_time_days = st.number_input("Lead Time (days)", 1, 30, 7)
    
    # Calculate safety stock using sku_data (real SKU codes when available)
    if product_col:
        try:
            from scipy.stats import norm
            z_score = norm.ppf(service_level)

            if units_col and units_col in sku_data.columns:
                if date_col and date_col in sku_data.columns:
                    daily = (
                        sku_data.groupby([product_col, date_col])[units_col]
                        .sum().reset_index()
                    )
                    demand_stats = (
                        daily.groupby(product_col)[units_col]
                        .agg(['mean', 'std']).reset_index()
                    )
                else:
                    demand_stats = (
                        sku_data.groupby(product_col)[units_col]
                        .agg(['mean', 'std']).reset_index()
                    )
                demand_stats = demand_stats.dropna()
                demand_stats['std'] = demand_stats['std'].fillna(demand_stats['mean'] * 0.3)
                demand_stats['Safety_Stock']  = z_score * demand_stats['std'] * np.sqrt(lead_time_days)
                demand_stats['Reorder_Point'] = demand_stats['mean'] * lead_time_days + demand_stats['Safety_Stock']

                top_demand = demand_stats.nlargest(10, 'mean')
                sku_lbl = "Mã SKU" if using_sku_lvl else "Nhóm"
                st.write(f"**Safety Stock (Top 10 {sku_lbl} — nhu cầu cao nhất):**")
                for _, row in top_demand.iterrows():
                    st.write(f"**{row[product_col]}**")
                    st.write(f"  Safety Stock: {row['Safety_Stock']:.1f} units")
                    st.write(f"  Reorder Point: {row['Reorder_Point']:.1f} units")
                    st.markdown("---")
            else:
                st.info("Cần cột số lượng (units_sold) để tính safety stock.")
        except Exception as e:
            st.error(f"Error calculating safety stock: {str(e)}")

with col2:
    st.subheader("🔄 Replenishment Schedule")
    
    # Generate replenishment recommendations
    current_date = pd.Timestamp(datetime.now().date())

    st.write("**Recommended Actions by Date:**")

    for i in range(0, min(len(forecasts), 14), 2):  # Every 2 days for next 2 weeks
        date = pd.Timestamp(forecasts.iloc[i]['Date'])
        predicted_sales = forecasts.iloc[i]['Predicted_Sales']
        is_spike = forecasts.iloc[i].get('Is_Spike', False)

        days_ahead = (date - current_date).days
        
        if days_ahead >= 0:
            if is_spike:
                action = "🔴 **URGENT:** Increase inventory by 50%"
                color = "error"
            elif predicted_sales > forecasts['Predicted_Sales'].mean():
                action = "🟡 **MODERATE:** Standard replenishment + 20%"
                color = "warning"
            else:
                action = "🟢 **LOW:** Standard replenishment"
                color = "success"
            
            if color == "error":
                st.error(f"**{date.strftime('%m/%d')}** - {action}")
            elif color == "warning":
                st.warning(f"**{date.strftime('%m/%d')}** - {action}")
            else:
                st.success(f"**{date.strftime('%m/%d')}** - {action}")

# Advanced Analytics
st.markdown("---")
st.header("🔬 Advanced Analytics")

tab1, tab2, tab3 = st.tabs(["Demand Patterns", "Seasonal Analysis", "Risk Assessment"])

with tab1:
    st.subheader("📈 Demand Pattern Analysis")
    
    # Analyze demand patterns
    forecasts['Day_of_Week'] = forecasts['Date'].dt.day_name()
    forecasts['Week_Number'] = forecasts['Date'].dt.isocalendar().week
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Daily pattern
        daily_pattern = forecasts.groupby('Day_of_Week')['Predicted_Sales'].mean().reindex([
            'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'
        ])
        
        fig = px.bar(
            x=daily_pattern.index,
            y=daily_pattern.values,
            title="Average Demand by Day of Week",
            labels={'x': 'Day of Week', 'y': 'Average Sales ($)'}
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Weekly trend
        weekly_pattern = forecasts.groupby('Week_Number')['Predicted_Sales'].mean()
        
        fig = px.line(
            x=weekly_pattern.index,
            y=weekly_pattern.values,
            title="Weekly Demand Trend",
            labels={'x': 'Week Number', 'y': 'Average Sales ($)'}
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("🗓️ Seasonal Analysis")
    
    # Seasonal decomposition (simplified)
    forecasts['Month'] = forecasts['Date'].dt.month
    monthly_avg = forecasts.groupby('Month')['Predicted_Sales'].mean()
    
    # Calculate seasonal index
    overall_avg = forecasts['Predicted_Sales'].mean()
    seasonal_index = monthly_avg / overall_avg
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=list(range(1, 13)),
        y=seasonal_index.values,
        mode='lines+markers',
        name='Seasonal Index',
        line=dict(color='blue', width=3),
        marker=dict(size=8)
    ))
    
    fig.add_hline(y=1.0, line_dash="dash", line_color="red", annotation_text="Baseline")
    
    fig.update_layout(
        title="Seasonal Demand Index by Month",
        xaxis_title="Month",
        yaxis_title="Seasonal Index",
        height=400,
        xaxis=dict(tickmode='array', tickvals=list(range(1, 13)), 
                  ticktext=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                           'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Seasonal insights
    peak_month = seasonal_index.idxmax()
    low_month = seasonal_index.idxmin()
    
    col1, col2 = st.columns(2)
    with col1:
        st.info(f"**Peak Season:** Month {peak_month} (Index: {seasonal_index[peak_month]:.2f})")
    with col2:
        st.info(f"**Low Season:** Month {low_month} (Index: {seasonal_index[low_month]:.2f})")

with tab3:
    st.subheader("⚠️ Risk Assessment")
    
    # Calculate various risk metrics
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Demand Volatility Risk:**")
        
        volatility = forecasts['Predicted_Sales'].std() / forecasts['Predicted_Sales'].mean()
        
        if volatility > 0.3:
            risk_level = "🔴 HIGH"
            risk_color = "error"
        elif volatility > 0.15:
            risk_level = "🟡 MEDIUM"
            risk_color = "warning"
        else:
            risk_level = "🟢 LOW"
            risk_color = "success"
        
        if risk_color == "error":
            st.error(f"Risk Level: {risk_level}")
        elif risk_color == "warning":
            st.warning(f"Risk Level: {risk_level}")
        else:
            st.success(f"Risk Level: {risk_level}")
        
        st.write(f"Coefficient of Variation: {volatility:.3f}")
        
        # Risk distribution
        fig = px.histogram(
            forecasts,
            x='Predicted_Sales',
            nbins=20,
            title="Demand Distribution",
            labels={'Predicted_Sales': 'Predicted Sales ($)'}
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.write("**Stockout Risk Analysis:**")
        
        # Calculate percentiles
        p10 = forecasts['Predicted_Sales'].quantile(0.10)
        p90 = forecasts['Predicted_Sales'].quantile(0.90)
        median = forecasts['Predicted_Sales'].median()
        
        st.write(f"10th Percentile: ${p10:,.0f}")
        st.write(f"Median: ${median:,.0f}")
        st.write(f"90th Percentile: ${p90:,.0f}")
        
        # Risk scenarios
        risk_range = p90 - p10
        st.write(f"**Risk Range:** ${risk_range:,.0f}")
        
        if risk_range > median * 0.5:
            st.error("⚠️ High variability - consider dynamic safety stock")
        else:
            st.success("✅ Stable demand pattern")

# Export and Reporting
st.markdown("---")
st.header("📄 Export & Reporting")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("📥 Export Predictions"):
        # Prepare comprehensive export data
        export_data = forecasts.copy()
        export_data['Recommendation'] = export_data.apply(
            lambda row: 'INCREASE_STOCK' if row['Is_Spike'] else 'STANDARD', axis=1
        )
        
        csv = export_data.to_csv(index=False)
        st.download_button(
            label="Download Predictions CSV",
            data=csv,
            file_name=f"demand_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

with col2:
    if st.button("📊 Generate Action Plan"):
        # Create action plan
        action_plan = []
        action_plan.append("WAREHOUSE DEMAND SPIKE ACTION PLAN")
        action_plan.append("=" * 50)
        action_plan.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        action_plan.append(f"Forecast Period: {len(forecasts)} days")
        action_plan.append("")
        action_plan.append("IMMEDIATE ACTIONS (Next 7 Days):")
        action_plan.append("-" * 40)
        
        next_week = forecasts[forecasts['Date'] <= (datetime.now().date() + timedelta(days=7))]
        immediate_spikes = next_week[next_week['Is_Spike']]
        
        if len(immediate_spikes) > 0:
            for _, row in immediate_spikes.iterrows():
                action_plan.append(f"• {row['Date'].strftime('%Y-%m-%d')}: Increase inventory by {row['Spike_Intensity']:.0f}%")
        else:
            action_plan.append("• No immediate demand spikes predicted")
        
        action_plan.append("")
        action_plan.append("MEDIUM TERM ACTIONS (Next 30 Days):")
        action_plan.append("-" * 40)
        total_spikes = len(forecasts[forecasts['Is_Spike']])
        action_plan.append(f"• Total spike days predicted: {total_spikes}")
        action_plan.append(f"• Average daily demand: ${forecasts['Predicted_Sales'].mean():,.0f}")
        action_plan.append(f"• Peak demand date: {forecasts.loc[forecasts['Predicted_Sales'].idxmax(), 'Date'].strftime('%Y-%m-%d')}")
        
        plan_text = "\n".join(action_plan)
        
        st.download_button(
            label="Download Action Plan",
            data=plan_text,
            file_name=f"action_plan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain"
        )

with col3:
    if st.button("📈 Export Dashboard Data"):
        # Create comprehensive dashboard export
        dashboard_data = {
            'summary_metrics': {
                'total_forecast_days': len(forecasts),
                'spike_days': int(forecasts['Is_Spike'].sum()),
                'max_spike_intensity': float(forecasts['Spike_Intensity'].max()),
                'average_daily_demand': float(forecasts['Predicted_Sales'].mean()),
                'peak_demand_date': forecasts.loc[forecasts['Predicted_Sales'].idxmax(), 'Date'].strftime('%Y-%m-%d')
            },
            'forecasts': forecasts.to_dict('records')
        }
        
        import json
        json_data = json.dumps(dashboard_data, indent=2, default=str)
        
        st.download_button(
            label="Download JSON Data",
            data=json_data,
            file_name=f"dashboard_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )
