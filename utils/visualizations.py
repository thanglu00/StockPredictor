import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DashboardVisualizations:
    """
    Visualization utilities for warehouse management dashboard
    Provides standardized charts and graphs for inventory analysis
    """
    
    def __init__(self):
        self.color_palette = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e',
            'success': '#2ca02c',
            'warning': '#d62728',
            'info': '#17becf',
            'light': '#bcbd22',
            'dark': '#7f7f7f'
        }
        
        self.chart_config = {
            'displayModeBar': False,
            'displaylogo': False,
            'modeBarButtonsToRemove': ['pan2d', 'lasso2d']
        }
    
    def create_sales_trend_chart(self, data, date_col='Invoice Date', sales_col='Total Sales'):
        """
        Create a sales trend line chart
        """
        try:
            if date_col not in data.columns or sales_col not in data.columns:
                return self.create_empty_chart("Missing required columns for sales trend")
            
            # Ensure date column is datetime
            if not pd.api.types.is_datetime64_any_dtype(data[date_col]):
                data[date_col] = pd.to_datetime(data[date_col], errors='coerce')
            
            # Group by date and sum sales
            daily_sales = data.groupby(data[date_col].dt.date)[sales_col].sum().reset_index()
            daily_sales.columns = ['Date', 'Sales']
            
            fig = px.line(
                daily_sales,
                x='Date',
                y='Sales',
                title='Sales Trend Over Time',
                labels={'Sales': 'Total Sales ($)', 'Date': 'Date'}
            )
            
            fig.update_traces(
                line=dict(color=self.color_palette['primary'], width=3),
                hovertemplate='<b>Date:</b> %{x}<br><b>Sales:</b> $%{y:,.0f}<extra></extra>'
            )
            
            fig.update_layout(
                height=400,
                showlegend=False,
                hovermode='x unified'
            )
            
            return fig
            
        except Exception as e:
            return self.create_error_chart(f"Error creating sales trend chart: {str(e)}")
    
    def create_product_performance_chart(self, data, product_col='Product', sales_col='Total Sales', top_n=10):
        """
        Create a horizontal bar chart for top products by sales
        """
        try:
            if product_col not in data.columns or sales_col not in data.columns:
                return self.create_empty_chart("Missing required columns for product performance")
            
            # Group by product and sum sales
            product_sales = data.groupby(product_col)[sales_col].sum().sort_values(ascending=False).head(top_n)
            
            fig = px.bar(
                x=product_sales.values,
                y=product_sales.index,
                orientation='h',
                title=f'Top {top_n} Products by Sales',
                labels={'x': 'Total Sales ($)', 'y': 'Product'},
                color=product_sales.values,
                color_continuous_scale='Viridis'
            )
            
            fig.update_traces(
                hovertemplate='<b>Product:</b> %{y}<br><b>Sales:</b> $%{x:,.0f}<extra></extra>'
            )
            
            fig.update_layout(
                height=400,
                showlegend=False,
                coloraxis_showscale=False,
                yaxis={'categoryorder': 'total ascending'}
            )
            
            return fig
            
        except Exception as e:
            return self.create_error_chart(f"Error creating product performance chart: {str(e)}")
    
    def create_regional_analysis_chart(self, data, region_col='State', sales_col='Total Sales', chart_type='bar'):
        """
        Create regional sales analysis chart
        """
        try:
            if region_col not in data.columns or sales_col not in data.columns:
                return self.create_empty_chart("Missing required columns for regional analysis")
            
            # Group by region and sum sales
            regional_sales = data.groupby(region_col)[sales_col].sum().sort_values(ascending=False).head(15)
            
            if chart_type == 'pie':
                fig = px.pie(
                    values=regional_sales.values,
                    names=regional_sales.index,
                    title='Sales Distribution by Region'
                )
                fig.update_traces(
                    textposition='inside',
                    textinfo='percent+label',
                    hovertemplate='<b>%{label}</b><br>Sales: $%{value:,.0f}<br>Percentage: %{percent}<extra></extra>'
                )
            else:
                fig = px.bar(
                    x=regional_sales.values,
                    y=regional_sales.index,
                    orientation='h',
                    title='Sales by Region',
                    labels={'x': 'Total Sales ($)', 'y': 'Region'},
                    color=regional_sales.values,
                    color_continuous_scale='Blues'
                )
                fig.update_traces(
                    hovertemplate='<b>Region:</b> %{y}<br><b>Sales:</b> $%{x:,.0f}<extra></extra>'
                )
                fig.update_layout(
                    coloraxis_showscale=False,
                    yaxis={'categoryorder': 'total ascending'}
                )
            
            fig.update_layout(height=400, showlegend=False)
            return fig
            
        except Exception as e:
            return self.create_error_chart(f"Error creating regional analysis chart: {str(e)}")
    
    def create_sales_method_chart(self, data, method_col='Sales Method', sales_col='Total Sales'):
        """
        Create sales method distribution pie chart
        """
        try:
            if method_col not in data.columns or sales_col not in data.columns:
                return self.create_empty_chart("Missing required columns for sales method analysis")
            
            method_sales = data.groupby(method_col)[sales_col].sum()
            
            fig = px.pie(
                values=method_sales.values,
                names=method_sales.index,
                title='Sales Distribution by Method',
                color_discrete_sequence=px.colors.qualitative.Set3
            )
            
            fig.update_traces(
                textposition='inside',
                textinfo='percent+label',
                hovertemplate='<b>%{label}</b><br>Sales: $%{value:,.0f}<br>Percentage: %{percent}<extra></extra>'
            )
            
            fig.update_layout(height=400)
            return fig
            
        except Exception as e:
            return self.create_error_chart(f"Error creating sales method chart: {str(e)}")
    
    def create_inventory_histogram(self, data, units_col='Units Sold', bins=30):
        """
        Create histogram for inventory distribution
        """
        try:
            if units_col not in data.columns:
                return self.create_empty_chart("Missing required column for inventory histogram")
            
            fig = px.histogram(
                data,
                x=units_col,
                nbins=bins,
                title='Distribution of Units Sold per Transaction',
                labels={units_col: 'Units Sold', 'count': 'Frequency'},
                color_discrete_sequence=[self.color_palette['info']]
            )
            
            fig.update_traces(
                marker_line_color='darkblue',
                marker_line_width=1,
                hovertemplate='<b>Units:</b> %{x}<br><b>Count:</b> %{y}<extra></extra>'
            )
            
            fig.update_layout(height=400, showlegend=False)
            return fig
            
        except Exception as e:
            return self.create_error_chart(f"Error creating inventory histogram: {str(e)}")
    
    def create_profit_analysis_chart(self, data, sales_col='Total Sales', profit_col='Operating Profit', sample_size=1000):
        """
        Create profit margin analysis scatter plot
        """
        try:
            if sales_col not in data.columns or profit_col not in data.columns:
                return self.create_empty_chart("Missing required columns for profit analysis")
            
            # Calculate profit margin
            analysis_data = data.copy()
            analysis_data['Profit_Margin'] = np.where(
                analysis_data[sales_col] > 0,
                (analysis_data[profit_col] / analysis_data[sales_col]) * 100,
                0
            )
            
            # Sample data for performance
            if len(analysis_data) > sample_size:
                analysis_data = analysis_data.sample(sample_size)
            
            fig = px.scatter(
                analysis_data,
                x=sales_col,
                y='Profit_Margin',
                title='Profit Margin vs Sales Amount',
                labels={sales_col: 'Sales ($)', 'Profit_Margin': 'Profit Margin (%)'},
                opacity=0.6,
                color='Profit_Margin',
                color_continuous_scale='RdYlGn'
            )
            
            fig.update_traces(
                hovertemplate='<b>Sales:</b> $%{x:,.0f}<br><b>Profit Margin:</b> %{y:.1f}%<extra></extra>'
            )
            
            fig.update_layout(height=400, coloraxis_showscale=False)
            return fig
            
        except Exception as e:
            return self.create_error_chart(f"Error creating profit analysis chart: {str(e)}")
    
    def create_forecast_chart(self, historical_data, forecast_data, date_col='Date', value_col='Sales'):
        """
        Create combined historical and forecast chart
        """
        try:
            fig = go.Figure()
            
            # Add historical data
            if historical_data is not None and not historical_data.empty:
                fig.add_trace(go.Scatter(
                    x=historical_data[date_col],
                    y=historical_data[value_col],
                    mode='lines',
                    name='Historical',
                    line=dict(color=self.color_palette['primary'], width=2),
                    hovertemplate='<b>Date:</b> %{x}<br><b>Sales:</b> $%{y:,.0f}<extra></extra>'
                ))
            
            # Add forecast data
            if forecast_data is not None and not forecast_data.empty:
                fig.add_trace(go.Scatter(
                    x=forecast_data[date_col],
                    y=forecast_data[value_col],
                    mode='lines',
                    name='Forecast',
                    line=dict(color=self.color_palette['warning'], width=2, dash='dash'),
                    hovertemplate='<b>Date:</b> %{x}<br><b>Predicted Sales:</b> $%{y:,.0f}<extra></extra>'
                ))
                
                # Add confidence intervals if available
                if 'Lower_Bound' in forecast_data.columns and 'Upper_Bound' in forecast_data.columns:
                    fig.add_trace(go.Scatter(
                        x=forecast_data[date_col],
                        y=forecast_data['Upper_Bound'],
                        mode='lines',
                        line=dict(width=0),
                        showlegend=False,
                        hoverinfo='skip'
                    ))
                    
                    fig.add_trace(go.Scatter(
                        x=forecast_data[date_col],
                        y=forecast_data['Lower_Bound'],
                        mode='lines',
                        line=dict(width=0),
                        fill='tonexty',
                        fillcolor='rgba(255, 127, 14, 0.2)',
                        name='Confidence Interval',
                        hoverinfo='skip'
                    ))
            
            fig.update_layout(
                title='Sales History & Forecast',
                xaxis_title='Date',
                yaxis_title='Sales ($)',
                height=500,
                hovermode='x unified'
            )
            
            return fig
            
        except Exception as e:
            return self.create_error_chart(f"Error creating forecast chart: {str(e)}")
    
    def create_demand_spike_chart(self, forecast_data):
        """
        Create demand spike detection chart
        """
        try:
            if forecast_data is None or forecast_data.empty:
                return self.create_empty_chart("No forecast data available for spike analysis")
            
            fig = go.Figure()
            
            # Add main forecast line
            fig.add_trace(go.Scatter(
                x=forecast_data['Date'],
                y=forecast_data['Predicted_Sales'],
                mode='lines',
                name='Predicted Demand',
                line=dict(color=self.color_palette['primary'], width=2),
                hovertemplate='<b>Date:</b> %{x}<br><b>Predicted Sales:</b> $%{y:,.0f}<extra></extra>'
            ))
            
            # Add moving average if available
            if 'Moving_Avg_7' in forecast_data.columns:
                fig.add_trace(go.Scatter(
                    x=forecast_data['Date'],
                    y=forecast_data['Moving_Avg_7'],
                    mode='lines',
                    name='7-Day Moving Average',
                    line=dict(color=self.color_palette['success'], width=1, dash='dot'),
                    hovertemplate='<b>Date:</b> %{x}<br><b>7-Day Avg:</b> $%{y:,.0f}<extra></extra>'
                ))
            
            # Add spike threshold if available
            if 'Spike_Threshold' in forecast_data.columns:
                fig.add_trace(go.Scatter(
                    x=forecast_data['Date'],
                    y=forecast_data['Spike_Threshold'],
                    mode='lines',
                    name='Spike Threshold',
                    line=dict(color=self.color_palette['warning'], width=1, dash='dash'),
                    hovertemplate='<b>Date:</b> %{x}<br><b>Threshold:</b> $%{y:,.0f}<extra></extra>'
                ))
            
            # Highlight spike days
            if 'Is_Spike' in forecast_data.columns:
                spike_data = forecast_data[forecast_data['Is_Spike']]
                if not spike_data.empty:
                    fig.add_trace(go.Scatter(
                        x=spike_data['Date'],
                        y=spike_data['Predicted_Sales'],
                        mode='markers',
                        name='Demand Spikes',
                        marker=dict(
                            color=self.color_palette['warning'],
                            size=10,
                            symbol='triangle-up'
                        ),
                        hovertemplate='<b>Spike Date:</b> %{x}<br><b>Predicted Sales:</b> $%{y:,.0f}<extra></extra>'
                    ))
            
            fig.update_layout(
                title='Demand Forecast with Spike Detection',
                xaxis_title='Date',
                yaxis_title='Predicted Sales ($)',
                height=500,
                hovermode='x unified'
            )
            
            return fig
            
        except Exception as e:
            return self.create_error_chart(f"Error creating demand spike chart: {str(e)}")
    
    def create_seasonal_analysis_chart(self, data, period_col='Month', value_col='Sales'):
        """
        Create seasonal analysis chart
        """
        try:
            if data is None or data.empty:
                return self.create_empty_chart("No data available for seasonal analysis")
            
            # Calculate seasonal index
            if period_col in data.columns and value_col in data.columns:
                period_avg = data.groupby(period_col)[value_col].mean()
                overall_avg = data[value_col].mean()
                seasonal_index = period_avg / overall_avg
                
                fig = go.Figure()
                
                fig.add_trace(go.Scatter(
                    x=seasonal_index.index,
                    y=seasonal_index.values,
                    mode='lines+markers',
                    name='Seasonal Index',
                    line=dict(color=self.color_palette['primary'], width=3),
                    marker=dict(size=8, color=self.color_palette['secondary']),
                    hovertemplate='<b>Period:</b> %{x}<br><b>Seasonal Index:</b> %{y:.2f}<extra></extra>'
                ))
                
                # Add baseline
                fig.add_hline(
                    y=1.0,
                    line_dash="dash",
                    line_color=self.color_palette['warning'],
                    annotation_text="Baseline (1.0)"
                )
                
                fig.update_layout(
                    title='Seasonal Analysis - Demand Index by Period',
                    xaxis_title='Period',
                    yaxis_title='Seasonal Index',
                    height=400
                )
                
                return fig
            else:
                return self.create_empty_chart("Required columns not found for seasonal analysis")
                
        except Exception as e:
            return self.create_error_chart(f"Error creating seasonal analysis chart: {str(e)}")
    
    def create_inventory_risk_chart(self, data, value_col='Predicted_Sales'):
        """
        Create inventory risk distribution chart
        """
        try:
            if data is None or data.empty or value_col not in data.columns:
                return self.create_empty_chart("No data available for risk analysis")
            
            fig = px.histogram(
                data,
                x=value_col,
                nbins=20,
                title='Demand Distribution - Risk Analysis',
                labels={value_col: 'Predicted Sales ($)', 'count': 'Frequency'},
                color_discrete_sequence=[self.color_palette['info']]
            )
            
            # Add percentile lines
            p10 = data[value_col].quantile(0.10)
            p50 = data[value_col].quantile(0.50)
            p90 = data[value_col].quantile(0.90)
            
            fig.add_vline(x=p10, line_dash="dash", line_color="red", annotation_text="10th Percentile")
            fig.add_vline(x=p50, line_dash="dash", line_color="green", annotation_text="Median")
            fig.add_vline(x=p90, line_dash="dash", line_color="red", annotation_text="90th Percentile")
            
            fig.update_layout(height=400, showlegend=False)
            return fig
            
        except Exception as e:
            return self.create_error_chart(f"Error creating risk chart: {str(e)}")
    
    def create_feature_importance_chart(self, importance_data, top_n=15):
        """
        Create feature importance chart for ML models
        """
        try:
            if importance_data is None or importance_data.empty:
                return self.create_empty_chart("No feature importance data available")
            
            # Take top N features
            plot_data = importance_data.head(top_n)
            
            fig = px.bar(
                plot_data,
                x='Importance',
                y='Feature',
                orientation='h',
                title=f'Top {top_n} Most Important Features',
                labels={'Importance': 'Feature Importance', 'Feature': 'Features'},
                color='Importance',
                color_continuous_scale='Viridis'
            )
            
            fig.update_traces(
                hovertemplate='<b>Feature:</b> %{y}<br><b>Importance:</b> %{x:.3f}<extra></extra>'
            )
            
            fig.update_layout(
                height=500,
                coloraxis_showscale=False,
                yaxis={'categoryorder': 'total ascending'}
            )
            
            return fig
            
        except Exception as e:
            return self.create_error_chart(f"Error creating feature importance chart: {str(e)}")
    
    def create_model_performance_chart(self, actual, predicted, model_name="Model"):
        """
        Create actual vs predicted performance chart
        """
        try:
            if actual is None or predicted is None:
                return self.create_empty_chart("No performance data available")
            
            fig = go.Figure()
            
            # Add scatter plot
            fig.add_trace(go.Scatter(
                x=actual,
                y=predicted,
                mode='markers',
                name='Predictions',
                marker=dict(
                    color=self.color_palette['primary'],
                    opacity=0.6,
                    size=6
                ),
                hovertemplate='<b>Actual:</b> $%{x:,.0f}<br><b>Predicted:</b> $%{y:,.0f}<extra></extra>'
            ))
            
            # Add perfect prediction line
            min_val = min(actual.min(), predicted.min())
            max_val = max(actual.max(), predicted.max())
            
            fig.add_trace(go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='Perfect Prediction',
                line=dict(color=self.color_palette['warning'], dash='dash', width=2),
                hoverinfo='skip'
            ))
            
            fig.update_layout(
                title=f'{model_name} - Actual vs Predicted Sales',
                xaxis_title='Actual Sales ($)',
                yaxis_title='Predicted Sales ($)',
                height=400
            )
            
            return fig
            
        except Exception as e:
            return self.create_error_chart(f"Error creating performance chart: {str(e)}")
    
    def create_empty_chart(self, message="No data available"):
        """
        Create an empty chart with a message
        """
        fig = go.Figure()
        
        fig.add_annotation(
            text=message,
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            xanchor='center', yanchor='middle',
            showarrow=False,
            font=dict(size=16, color="gray")
        )
        
        fig.update_layout(
            height=400,
            xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            plot_bgcolor='white'
        )
        
        return fig
    
    def create_error_chart(self, error_message):
        """
        Create an error chart with error message
        """
        fig = go.Figure()
        
        fig.add_annotation(
            text=f"Error: {error_message}",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            xanchor='center', yanchor='middle',
            showarrow=False,
            font=dict(size=14, color="red")
        )
        
        fig.update_layout(
            height=400,
            xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            plot_bgcolor='white'
        )
        
        return fig
    
    def create_kpi_gauge(self, value, title, min_val=0, max_val=100, threshold_good=80, threshold_warning=60):
        """
        Create a KPI gauge chart
        """
        try:
            # Determine color based on thresholds
            if value >= threshold_good:
                color = self.color_palette['success']
            elif value >= threshold_warning:
                color = self.color_palette['warning']
            else:
                color = self.color_palette['warning']
            
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = value,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': title},
                delta = {'reference': threshold_good},
                gauge = {
                    'axis': {'range': [None, max_val]},
                    'bar': {'color': color},
                    'steps': [
                        {'range': [0, threshold_warning], 'color': "lightgray"},
                        {'range': [threshold_warning, threshold_good], 'color': "gray"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': threshold_good
                    }
                }
            ))
            
            fig.update_layout(height=300)
            return fig
            
        except Exception as e:
            return self.create_error_chart(f"Error creating KPI gauge: {str(e)}")
    
    def create_multi_metric_chart(self, data_dict, title="Multi-Metric Analysis"):
        """
        Create a chart with multiple metrics on different y-axes
        """
        try:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            
            colors = [self.color_palette['primary'], self.color_palette['secondary'], 
                     self.color_palette['success'], self.color_palette['warning']]
            
            for i, (metric_name, metric_data) in enumerate(data_dict.items()):
                use_secondary = i % 2 == 1  # Alternate between primary and secondary y-axis
                
                fig.add_trace(
                    go.Scatter(
                        x=metric_data.get('x', []),
                        y=metric_data.get('y', []),
                        mode='lines+markers',
                        name=metric_name,
                        line=dict(color=colors[i % len(colors)], width=2),
                        marker=dict(size=6)
                    ),
                    secondary_y=use_secondary
                )
            
            fig.update_layout(
                title=title,
                height=400,
                hovermode='x unified'
            )
            
            return fig
            
        except Exception as e:
            return self.create_error_chart(f"Error creating multi-metric chart: {str(e)}")
    
    def apply_theme(self, fig, theme='default'):
        """
        Apply consistent theming to charts
        """
        try:
            if theme == 'dark':
                fig.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_color='white'
                )
            else:
                fig.update_layout(
                    plot_bgcolor='white',
                    paper_bgcolor='white',
                    font_color='black'
                )
            
            # Apply consistent margins and styling
            fig.update_layout(
                margin=dict(l=20, r=20, t=40, b=20),
                font=dict(family="Arial, sans-serif", size=12)
            )
            
            return fig
            
        except Exception as e:
            st.error(f"Error applying theme: {str(e)}")
            return fig

# Utility functions for creating dashboard components
def create_metric_card(title, value, delta=None, help_text=None):
    """
    Create a standardized metric card
    """
    col1, col2 = st.columns([3, 1])
    
    with col1:
        if delta is not None:
            st.metric(
                label=title,
                value=value,
                delta=delta,
                help=help_text
            )
        else:
            st.metric(
                label=title,
                value=value,
                help=help_text
            )

def create_status_indicator(status, message):
    """
    Create a status indicator with appropriate styling
    """
    if status == 'success':
        st.success(f"✅ {message}")
    elif status == 'warning':
        st.warning(f"⚠️ {message}")
    elif status == 'error':
        st.error(f"❌ {message}")
    else:
        st.info(f"ℹ️ {message}")

def format_currency(value):
    """
    Format currency values consistently
    """
    if pd.isna(value):
        return "$0"
    
    if abs(value) >= 1e9:
        return f"${value/1e9:.1f}B"
    elif abs(value) >= 1e6:
        return f"${value/1e6:.1f}M"
    elif abs(value) >= 1e3:
        return f"${value/1e3:.1f}K"
    else:
        return f"${value:,.0f}"

def format_percentage(value, decimals=1):
    """
    Format percentage values consistently
    """
    if pd.isna(value):
        return "0.0%"
    return f"{value:.{decimals}f}%"

def create_data_table(data, title=None, max_rows=100):
    """
    Create a standardized data table
    """
    if title:
        st.subheader(title)
    
    if data is not None and not data.empty:
        # Limit rows for performance
        display_data = data.head(max_rows)
        
        st.dataframe(
            display_data,
            use_container_width=True,
            height=min(400, len(display_data) * 35 + 38)  # Dynamic height
        )
        
        if len(data) > max_rows:
            st.info(f"Showing first {max_rows} rows of {len(data)} total rows")
    else:
        st.info("No data available to display")
