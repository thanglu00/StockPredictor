import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from utils.ml_models import MLForecaster
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="ML Forecasting - WMS",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Machine Learning Forecasting")
st.markdown("Build and train ML models for demand forecasting and inventory optimization")

# Initialize ML forecaster
ml_forecaster = MLForecaster()

# Check if data is available
if st.session_state.sales_data is None:
    st.error("❌ No sales data available. Please upload data first.")
    st.stop()

# Model Configuration
st.header("⚙️ Model Configuration")

col1, col2, col3 = st.columns(3)

with col1:
    model_type = st.selectbox(
        "Select ML Algorithm",
        ["Random Forest", "Gradient Boosting", "Linear Regression"],
        help="Choose the machine learning algorithm for forecasting"
    )

with col2:
    test_size = st.slider(
        "Test Set Size (%)",
        min_value=10,
        max_value=40,
        value=20,
        help="Percentage of data to use for testing"
    ) / 100

with col3:
    forecast_days = st.number_input(
        "Forecast Period (days)",
        min_value=7,
        max_value=365,
        value=30,
        help="Number of days to forecast into the future"
    )

# Feature Engineering
st.markdown("---")
st.header("🔧 Feature Engineering")

with st.expander("📊 View Feature Engineering Process", expanded=False):
    try:
        sales_data = st.session_state.sales_data.copy()
        
        # Prepare features for ML
        st.write("**Step 1: Data Preprocessing**")
        
        # Handle missing values
        initial_shape = sales_data.shape
        sales_data = sales_data.dropna()
        final_shape = sales_data.shape
        
        st.write(f"- Removed {initial_shape[0] - final_shape[0]} rows with missing values")
        st.write(f"- Final dataset: {final_shape[0]} rows, {final_shape[1]} columns")
        
        # Feature creation
        st.write("**Step 2: Feature Creation**")
        
        features_created = []
        
        # Date features
        if 'Invoice Date' in sales_data.columns:
            if not pd.api.types.is_datetime64_any_dtype(sales_data['Invoice Date']):
                sales_data['Invoice Date'] = pd.to_datetime(sales_data['Invoice Date'], errors='coerce')
            
            sales_data['Year'] = sales_data['Invoice Date'].dt.year
            sales_data['Month'] = sales_data['Invoice Date'].dt.month
            sales_data['Day'] = sales_data['Invoice Date'].dt.day
            sales_data['DayOfWeek'] = sales_data['Invoice Date'].dt.dayofweek
            sales_data['Quarter'] = sales_data['Invoice Date'].dt.quarter
            
            features_created.extend(['Year', 'Month', 'Day', 'DayOfWeek', 'Quarter'])
        
        # Categorical encoding
        categorical_cols = sales_data.select_dtypes(include=['object']).columns
        label_encoders = {}
        
        for col in categorical_cols:
            if col != 'Invoice Date':  # Skip date column
                le = LabelEncoder()
                try:
                    sales_data[f'{col}_encoded'] = le.fit_transform(sales_data[col].astype(str))
                    label_encoders[col] = le
                    features_created.append(f'{col}_encoded')
                except:
                    pass
        
        st.write(f"- Created {len(features_created)} engineered features")
        st.write(f"- Features: {', '.join(features_created[:10])}{'...' if len(features_created) > 10 else ''}")
        
        # Store processed data
        st.session_state.processed_ml_data = sales_data
        st.session_state.label_encoders = label_encoders
        
    except Exception as e:
        st.error(f"Error in feature engineering: {str(e)}")

# Model Training
st.markdown("---")
st.header("🎯 Model Training")

if st.button("🚀 Train ML Model", type="primary"):
    with st.spinner("Training machine learning model..."):
        try:
            # Prepare data for ML
            if 'processed_ml_data' not in st.session_state:
                st.error("Please complete feature engineering first")
                st.stop()
            
            ml_data = st.session_state.processed_ml_data.copy()
            
            # Select features and target
            numeric_cols = ml_data.select_dtypes(include=[np.number]).columns.tolist()
            
            # Remove target variable from features if it exists
            if 'Total Sales' in numeric_cols:
                target = 'Total Sales'
                features = [col for col in numeric_cols if col != target]
            else:
                st.error("Target variable 'Total Sales' not found")
                st.stop()
            
            X = ml_data[features].fillna(0)
            y = ml_data[target].fillna(0)
            
            # Train-test split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Select and train model
            if model_type == "Random Forest":
                model = RandomForestRegressor(n_estimators=100, random_state=42)
            elif model_type == "Gradient Boosting":
                model = GradientBoostingRegressor(n_estimators=100, random_state=42)
            else:  # Linear Regression
                model = LinearRegression()
            
            # Train model
            model.fit(X_train_scaled, y_train)
            
            # Make predictions
            y_pred_train = model.predict(X_train_scaled)
            y_pred_test = model.predict(X_test_scaled)
            
            # Calculate metrics
            train_mae = mean_absolute_error(y_train, y_pred_train)
            test_mae = mean_absolute_error(y_test, y_pred_test)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            train_r2 = r2_score(y_train, y_pred_train)
            test_r2 = r2_score(y_test, y_pred_test)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
            
            # Store model and results
            st.session_state.ml_model = model
            st.session_state.scaler = scaler
            st.session_state.feature_names = features
            st.session_state.model_metrics = {
                'train_mae': train_mae,
                'test_mae': test_mae,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
            st.session_state.predictions = {
                'y_test': y_test,
                'y_pred_test': y_pred_test,
                'y_train': y_train,
                'y_pred_train': y_pred_train
            }
            
            st.success("✅ Model trained successfully!")
            
        except Exception as e:
            st.error(f"Error training model: {str(e)}")

# Model Performance
if 'ml_model' in st.session_state:
    st.markdown("---")
    st.header("📊 Model Performance")
    
    # Display metrics
    col1, col2, col3, col4 = st.columns(4)
    
    metrics = st.session_state.model_metrics
    
    with col1:
        st.metric(
            "Test R² Score",
            f"{metrics['test_r2']:.3f}",
            delta=f"{metrics['test_r2'] - metrics['train_r2']:.3f}"
        )
    
    with col2:
        st.metric(
            "Test MAE",
            f"${metrics['test_mae']:,.0f}",
            delta=f"${metrics['test_mae'] - metrics['train_mae']:,.0f}"
        )
    
    with col3:
        st.metric(
            "Test RMSE",
            f"${metrics['test_rmse']:,.0f}",
            delta=f"${metrics['test_rmse'] - metrics['train_rmse']:,.0f}"
        )
    
    with col4:
        st.metric(
            "CV Score (mean)",
            f"{metrics['cv_mean']:.3f}",
            delta=f"±{metrics['cv_std']:.3f}"
        )
    
    # Performance visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        # Actual vs Predicted scatter plot
        predictions = st.session_state.predictions
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=predictions['y_test'],
            y=predictions['y_pred_test'],
            mode='markers',
            name='Test Data',
            marker=dict(color='blue', opacity=0.6),
            text='Test'
        ))
        
        # Add perfect prediction line
        min_val = min(predictions['y_test'].min(), predictions['y_pred_test'].min())
        max_val = max(predictions['y_test'].max(), predictions['y_pred_test'].max())
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Perfect Prediction',
            line=dict(color='red', dash='dash')
        ))
        
        fig.update_layout(
            title="Actual vs Predicted Sales",
            xaxis_title="Actual Sales ($)",
            yaxis_title="Predicted Sales ($)",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Residuals plot
        residuals = predictions['y_test'] - predictions['y_pred_test']
        
        fig = px.scatter(
            x=predictions['y_pred_test'],
            y=residuals,
            title="Residuals Plot",
            labels={'x': 'Predicted Sales ($)', 'y': 'Residuals ($)'}
        )
        fig.add_hline(y=0, line_dash="dash", line_color="red")
        fig.update_layout(height=400)
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance (for tree-based models)
    if hasattr(st.session_state.ml_model, 'feature_importances_'):
        st.subheader("🎯 Feature Importance")
        
        importances = st.session_state.ml_model.feature_importances_
        feature_names = st.session_state.feature_names
        
        # Create DataFrame for plotting
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False).head(15)
        
        fig = px.bar(
            importance_df,
            x='Importance',
            y='Feature',
            orientation='h',
            title="Top 15 Most Important Features",
            labels={'Importance': 'Feature Importance', 'Feature': 'Features'}
        )
        fig.update_layout(height=500)
        
        st.plotly_chart(fig, use_container_width=True)

# Forecasting
if 'ml_model' in st.session_state:
    st.markdown("---")
    st.header("🔮 Generate Forecasts")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📈 Generate Demand Forecast", type="primary"):
            with st.spinner("Generating forecasts..."):
                try:
                    # Create future dates
                    last_date = st.session_state.processed_ml_data['Invoice Date'].max()
                    future_dates = pd.date_range(
                        start=last_date + timedelta(days=1),
                        periods=forecast_days,
                        freq='D'
                    )
                    
                    # Create future data with engineered features
                    future_data = pd.DataFrame({'Invoice Date': future_dates})
                    future_data['Year'] = future_data['Invoice Date'].dt.year
                    future_data['Month'] = future_data['Invoice Date'].dt.month
                    future_data['Day'] = future_data['Invoice Date'].dt.day
                    future_data['DayOfWeek'] = future_data['Invoice Date'].dt.dayofweek
                    future_data['Quarter'] = future_data['Invoice Date'].dt.quarter
                    
                    # Add other features (use mean values from historical data)
                    for feature in st.session_state.feature_names:
                        if feature not in future_data.columns:
                            mean_value = st.session_state.processed_ml_data[feature].mean()
                            future_data[feature] = mean_value
                    
                    # Make predictions
                    X_future = future_data[st.session_state.feature_names].fillna(0)
                    X_future_scaled = st.session_state.scaler.transform(X_future)
                    
                    forecasts = st.session_state.ml_model.predict(X_future_scaled)
                    
                    # Store forecasts
                    forecast_df = pd.DataFrame({
                        'Date': future_dates,
                        'Predicted_Sales': forecasts
                    })
                    
                    st.session_state.forecasts = forecast_df
                    
                    st.success(f"✅ Generated {forecast_days}-day forecast successfully!")
                    
                except Exception as e:
                    st.error(f"Error generating forecasts: {str(e)}")
    
    with col2:
        if 'forecasts' in st.session_state:
            # Display forecast summary
            forecasts = st.session_state.forecasts
            total_forecast = forecasts['Predicted_Sales'].sum()
            avg_daily = forecasts['Predicted_Sales'].mean()
            max_day = forecasts.loc[forecasts['Predicted_Sales'].idxmax(), 'Date']
            
            st.write("**Forecast Summary:**")
            st.write(f"- Total predicted sales: ${total_forecast:,.0f}")
            st.write(f"- Average daily sales: ${avg_daily:,.0f}")
            st.write(f"- Peak demand date: {max_day.strftime('%Y-%m-%d')}")

# Forecast Visualization
if 'forecasts' in st.session_state:
    st.subheader("📊 Forecast Visualization")
    
    # Combine historical and forecast data for visualization
    try:
        # Get recent historical data
        historical = st.session_state.processed_ml_data.copy()
        if 'Invoice Date' in historical.columns:
            recent_historical = historical.groupby('Invoice Date')['Total Sales'].sum().reset_index()
            recent_historical = recent_historical.tail(30)  # Last 30 days
            recent_historical['Type'] = 'Historical'
            recent_historical = recent_historical.rename(columns={'Total Sales': 'Sales'})
            
            # Prepare forecast data
            forecasts = st.session_state.forecasts.copy()
            forecasts['Type'] = 'Forecast'
            forecasts = forecasts.rename(columns={'Predicted_Sales': 'Sales'})
            
            # Combine data
            combined_data = pd.concat([
                recent_historical[['Invoice Date', 'Sales', 'Type']].rename(columns={'Invoice Date': 'Date'}),
                forecasts[['Date', 'Sales', 'Type']]
            ], ignore_index=True)
            
            # Create visualization
            fig = px.line(
                combined_data,
                x='Date',
                y='Sales',
                color='Type',
                title=f"Sales History & {forecast_days}-Day Forecast",
                labels={'Sales': 'Sales ($)', 'Date': 'Date'}
            )
            
            fig.update_traces(
                line=dict(width=3),
                selector=dict(name='Historical')
            )
            fig.update_traces(
                line=dict(dash='dash', width=3),
                selector=dict(name='Forecast')
            )
            
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        
    except Exception as e:
        st.error(f"Error creating forecast visualization: {str(e)}")
    
    # Export forecasts
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📥 Export Forecast Data"):
            csv = st.session_state.forecasts.to_csv(index=False)
            st.download_button(
                label="Download Forecast CSV",
                data=csv,
                file_name=f"demand_forecast_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    with col2:
        if st.button("📊 Export Model Report"):
            # Create model report
            report = []
            report.append("MACHINE LEARNING FORECASTING REPORT")
            report.append("=" * 50)
            report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            report.append(f"Model Type: {model_type}")
            report.append(f"Forecast Period: {forecast_days} days")
            report.append("")
            report.append("MODEL PERFORMANCE:")
            report.append("-" * 30)
            
            if 'model_metrics' in st.session_state:
                metrics = st.session_state.model_metrics
                report.append(f"Test R² Score: {metrics['test_r2']:.3f}")
                report.append(f"Test MAE: ${metrics['test_mae']:,.2f}")
                report.append(f"Test RMSE: ${metrics['test_rmse']:,.2f}")
                report.append(f"Cross-validation Score: {metrics['cv_mean']:.3f} (±{metrics['cv_std']:.3f})")
            
            report.append("")
            report.append("FORECAST SUMMARY:")
            report.append("-" * 30)
            if 'forecasts' in st.session_state:
                forecasts = st.session_state.forecasts
                report.append(f"Total Predicted Sales: ${forecasts['Predicted_Sales'].sum():,.2f}")
                report.append(f"Average Daily Sales: ${forecasts['Predicted_Sales'].mean():,.2f}")
                report.append(f"Peak Sales Date: {forecasts.loc[forecasts['Predicted_Sales'].idxmax(), 'Date'].strftime('%Y-%m-%d')}")
            
            report_text = "\n".join(report)
            
            st.download_button(
                label="Download Model Report",
                data=report_text,
                file_name=f"ml_forecast_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )

# Model status in sidebar
st.sidebar.markdown("---")
st.sidebar.subheader("ML Model Status")
if 'ml_model' in st.session_state:
    st.sidebar.success("✅ Model trained")
    if 'model_metrics' in st.session_state:
        metrics = st.session_state.model_metrics
        st.sidebar.write(f"**Accuracy:** {metrics['test_r2']:.3f}")
        st.sidebar.write(f"**Model:** {model_type}")
else:
    st.sidebar.warning("⚠️ Model not trained")

if 'forecasts' in st.session_state:
    st.sidebar.success("✅ Forecasts generated")
    st.sidebar.write(f"**Period:** {forecast_days} days")
else:
    st.sidebar.info("ℹ️ No forecasts generated")
