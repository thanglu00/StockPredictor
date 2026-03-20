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
from utils import model_registry
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="ML Forecasting - WMS",
    page_icon="🤖",
    layout="wide"
)

from utils.auth import require_login, require_role, audit
if not require_login(): st.stop()
if not require_role(["analyst", "admin"]): st.stop()

st.title("🤖 Machine Learning Forecasting")
st.markdown("Huấn luyện và đánh giá mô hình ML để dự báo nhu cầu và tối ưu tồn kho.")

from utils.onboarding import require, show_progress_bar
show_progress_bar()
if not require(["data"]):
    st.stop()

# ── Load saved model (optional) ──────────────────────────────────────────────
active_version = model_registry.get_active_version()
if active_version and "ml_model" not in st.session_state:
    try:
        payload = model_registry.load_model(active_version)
        st.session_state.ml_model = payload["model"]
        st.session_state.scaler = payload["scaler"]
        st.session_state.feature_names = payload["feature_names"]
        st.session_state.active_model_version = active_version
        st.session_state.model_metrics = payload["metadata"].get("metrics", {})
        st.info(f"ℹ️ Auto-loaded active model **{active_version}** from registry.")
    except Exception:
        pass

# ── Model Configuration ───────────────────────────────────────────────────────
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

training_notes = st.text_input(
    "Training Notes (optional)",
    placeholder="e.g. 'Added Q4 data', 'Tuned hyperparameters'",
    help="Short note to identify this training run in the model registry"
)

# ── Feature Engineering ───────────────────────────────────────────────────────
st.markdown("---")
st.header("🔧 Feature Engineering")

with st.expander("📊 View Feature Engineering Process", expanded=False):
    try:
        sales_data = st.session_state.sales_data.copy()

        st.write("**Step 1: Data Preprocessing**")
        initial_shape = sales_data.shape
        sales_data = sales_data.dropna()
        final_shape = sales_data.shape
        st.write(f"- Removed {initial_shape[0] - final_shape[0]} rows with missing values")
        st.write(f"- Final dataset: {final_shape[0]} rows, {final_shape[1]} columns")

        st.write("**Step 2: Feature Creation**")
        features_created = []

        if 'Invoice Date' in sales_data.columns:
            if not pd.api.types.is_datetime64_any_dtype(sales_data['Invoice Date']):
                sales_data['Invoice Date'] = pd.to_datetime(sales_data['Invoice Date'], errors='coerce')
            sales_data['Year'] = sales_data['Invoice Date'].dt.year
            sales_data['Month'] = sales_data['Invoice Date'].dt.month
            sales_data['Day'] = sales_data['Invoice Date'].dt.day
            sales_data['DayOfWeek'] = sales_data['Invoice Date'].dt.dayofweek
            sales_data['Quarter'] = sales_data['Invoice Date'].dt.quarter
            features_created.extend(['Year', 'Month', 'Day', 'DayOfWeek', 'Quarter'])

        categorical_cols = sales_data.select_dtypes(include=['object']).columns
        label_encoders = {}
        for col in categorical_cols:
            if col != 'Invoice Date':
                le = LabelEncoder()
                try:
                    sales_data[f'{col}_encoded'] = le.fit_transform(sales_data[col].astype(str))
                    label_encoders[col] = le
                    features_created.append(f'{col}_encoded')
                except Exception:
                    pass

        st.write(f"- Created {len(features_created)} engineered features")
        st.write(f"- Features: {', '.join(features_created[:10])}{'...' if len(features_created) > 10 else ''}")

        st.session_state.processed_ml_data = sales_data
        st.session_state.label_encoders = label_encoders

    except Exception as e:
        st.error(f"Error in feature engineering: {str(e)}")

# ── Model Training ────────────────────────────────────────────────────────────
st.markdown("---")
st.header("🎯 Model Training")

if st.button("🚀 Train & Save ML Model", type="primary"):
    with st.spinner("Training machine learning model..."):
        try:
            if 'processed_ml_data' not in st.session_state:
                # run feature engineering inline
                sales_data = st.session_state.sales_data.copy().dropna()
                if 'Invoice Date' in sales_data.columns:
                    sales_data['Invoice Date'] = pd.to_datetime(sales_data['Invoice Date'], errors='coerce')
                    sales_data['Year'] = sales_data['Invoice Date'].dt.year
                    sales_data['Month'] = sales_data['Invoice Date'].dt.month
                    sales_data['Day'] = sales_data['Invoice Date'].dt.day
                    sales_data['DayOfWeek'] = sales_data['Invoice Date'].dt.dayofweek
                    sales_data['Quarter'] = sales_data['Invoice Date'].dt.quarter
                for col in sales_data.select_dtypes(include=['object']).columns:
                    if col != 'Invoice Date':
                        le = LabelEncoder()
                        try:
                            sales_data[f'{col}_encoded'] = le.fit_transform(sales_data[col].astype(str))
                        except Exception:
                            pass
                st.session_state.processed_ml_data = sales_data

            ml_data = st.session_state.processed_ml_data.copy()
            numeric_cols = ml_data.select_dtypes(include=[np.number]).columns.tolist()

            if 'Total Sales' not in numeric_cols:
                st.error("Target variable 'Total Sales' not found")
                st.stop()

            target = 'Total Sales'
            features = [col for col in numeric_cols if col != target]
            X = ml_data[features].fillna(0)
            y = ml_data[target].fillna(0)

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            if model_type == "Random Forest":
                model = RandomForestRegressor(n_estimators=100, random_state=42)
            elif model_type == "Gradient Boosting":
                model = GradientBoostingRegressor(n_estimators=100, random_state=42)
            else:
                model = LinearRegression()

            model.fit(X_train_scaled, y_train)
            y_pred_train = model.predict(X_train_scaled)
            y_pred_test = model.predict(X_test_scaled)

            train_mae = mean_absolute_error(y_train, y_pred_train)
            test_mae = mean_absolute_error(y_test, y_pred_test)
            train_rmse = float(np.sqrt(mean_squared_error(y_train, y_pred_train)))
            test_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))
            train_r2 = float(r2_score(y_train, y_pred_train))
            test_r2 = float(r2_score(y_test, y_pred_test))
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')

            metrics = {
                'train_mae': float(train_mae),
                'test_mae': float(test_mae),
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'cv_mean': float(cv_scores.mean()),
                'cv_std': float(cv_scores.std()),
            }

            # Build data_info for registry
            date_range = "—"
            if 'Invoice Date' in ml_data.columns:
                d_min = ml_data['Invoice Date'].min()
                d_max = ml_data['Invoice Date'].max()
                date_range = f"{d_min.date()} → {d_max.date()}"

            data_info = {
                "n_rows": int(len(ml_data)),
                "n_features": int(len(features)),
                "date_range": date_range,
            }

            # ── Save to registry ──
            version = model_registry.save_model(
                model=model,
                scaler=scaler,
                feature_names=features,
                target_name=target,
                metrics=metrics,
                model_type=model_type,
                data_info=data_info,
                notes=training_notes,
            )

            # Store in session state
            st.session_state.ml_model = model
            st.session_state.scaler = scaler
            st.session_state.feature_names = features
            st.session_state.model_metrics = metrics
            st.session_state.active_model_version = version
            st.session_state.predictions = {
                'y_test': y_test,
                'y_pred_test': y_pred_test,
                'y_train': y_train,
                'y_pred_train': y_pred_train
            }

            st.success(f"✅ Model trained and saved as **{version}**!")

        except Exception as e:
            st.error(f"Error training model: {str(e)}")

# ── Model Performance ─────────────────────────────────────────────────────────
if 'ml_model' in st.session_state and 'model_metrics' in st.session_state:
    st.markdown("---")
    st.header("📊 Model Performance")

    active_ver = st.session_state.get("active_model_version", "")
    if active_ver:
        st.caption(f"Active model version: **{active_ver}**")

    col1, col2, col3, col4 = st.columns(4)
    metrics = st.session_state.model_metrics

    with col1:
        st.metric("Test R² Score", f"{metrics['test_r2']:.3f}",
                  delta=f"{metrics['test_r2'] - metrics['train_r2']:.3f}")
    with col2:
        st.metric("Test MAE", f"${metrics['test_mae']:,.0f}",
                  delta=f"${metrics['test_mae'] - metrics['train_mae']:,.0f}")
    with col3:
        st.metric("Test RMSE", f"${metrics['test_rmse']:,.0f}",
                  delta=f"${metrics['test_rmse'] - metrics['train_rmse']:,.0f}")
    with col4:
        st.metric("CV Score (mean)", f"{metrics['cv_mean']:.3f}",
                  delta=f"±{metrics['cv_std']:.3f}")

    if 'predictions' in st.session_state:
        col1, col2 = st.columns(2)
        predictions = st.session_state.predictions

        with col1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=predictions['y_test'], y=predictions['y_pred_test'],
                mode='markers', name='Test Data',
                marker=dict(color='blue', opacity=0.6)
            ))
            min_val = min(predictions['y_test'].min(), predictions['y_pred_test'].min())
            max_val = max(predictions['y_test'].max(), predictions['y_pred_test'].max())
            fig.add_trace(go.Scatter(
                x=[min_val, max_val], y=[min_val, max_val],
                mode='lines', name='Perfect Prediction',
                line=dict(color='red', dash='dash')
            ))
            fig.update_layout(title="Actual vs Predicted Sales",
                              xaxis_title="Actual Sales ($)",
                              yaxis_title="Predicted Sales ($)", height=400)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            residuals = predictions['y_test'] - predictions['y_pred_test']
            fig = px.scatter(x=predictions['y_pred_test'], y=residuals,
                             title="Residuals Plot",
                             labels={'x': 'Predicted Sales ($)', 'y': 'Residuals ($)'})
            fig.add_hline(y=0, line_dash="dash", line_color="red")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    if hasattr(st.session_state.ml_model, 'feature_importances_'):
        st.subheader("🎯 Feature Importance")
        importances = st.session_state.ml_model.feature_importances_
        importance_df = pd.DataFrame({
            'Feature': st.session_state.feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False).head(15)

        fig = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                     title="Top 15 Most Important Features")
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

# ── Generate Forecasts ────────────────────────────────────────────────────────
if 'ml_model' in st.session_state:
    st.markdown("---")
    st.header("🔮 Generate Forecasts")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("📈 Generate Demand Forecast", type="primary"):
            with st.spinner("Generating forecasts..."):
                try:
                    ml_data = st.session_state.get('processed_ml_data', st.session_state.sales_data)
                    last_date = pd.to_datetime(ml_data['Invoice Date']).max()
                    future_dates = pd.date_range(
                        start=last_date + timedelta(days=1),
                        periods=forecast_days, freq='D'
                    )
                    future_data = pd.DataFrame({'Invoice Date': future_dates})
                    future_data['Year'] = future_data['Invoice Date'].dt.year
                    future_data['Month'] = future_data['Invoice Date'].dt.month
                    future_data['Day'] = future_data['Invoice Date'].dt.day
                    future_data['DayOfWeek'] = future_data['Invoice Date'].dt.dayofweek
                    future_data['Quarter'] = future_data['Invoice Date'].dt.quarter

                    for feature in st.session_state.feature_names:
                        if feature not in future_data.columns:
                            mean_value = ml_data[feature].mean() if feature in ml_data.columns else 0
                            future_data[feature] = mean_value

                    X_future = future_data[st.session_state.feature_names].fillna(0)
                    X_future_scaled = st.session_state.scaler.transform(X_future)
                    forecasts = st.session_state.ml_model.predict(X_future_scaled)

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
            forecasts = st.session_state.forecasts
            total_forecast = forecasts['Predicted_Sales'].sum()
            avg_daily = forecasts['Predicted_Sales'].mean()
            max_day = forecasts.loc[forecasts['Predicted_Sales'].idxmax(), 'Date']
            st.write("**Forecast Summary:**")
            st.write(f"- Total predicted sales: ${total_forecast:,.0f}")
            st.write(f"- Average daily sales: ${avg_daily:,.0f}")
            st.write(f"- Peak demand date: {max_day.strftime('%Y-%m-%d')}")

# ── Forecast Visualization ────────────────────────────────────────────────────
if 'forecasts' in st.session_state:
    st.subheader("📊 Forecast Visualization")
    try:
        ml_data = st.session_state.get('processed_ml_data', st.session_state.sales_data)
        if 'Invoice Date' in ml_data.columns:
            recent_historical = ml_data.groupby('Invoice Date')['Total Sales'].sum().reset_index()
            recent_historical = recent_historical.tail(30)
            recent_historical['Type'] = 'Historical'
            recent_historical = recent_historical.rename(columns={'Total Sales': 'Sales'})

            forecasts = st.session_state.forecasts.copy()
            forecasts['Type'] = 'Forecast'
            forecasts = forecasts.rename(columns={'Predicted_Sales': 'Sales'})

            combined_data = pd.concat([
                recent_historical[['Invoice Date', 'Sales', 'Type']].rename(columns={'Invoice Date': 'Date'}),
                forecasts[['Date', 'Sales', 'Type']]
            ], ignore_index=True)

            fig = px.line(combined_data, x='Date', y='Sales', color='Type',
                          title=f"Sales History & {forecast_days}-Day Forecast",
                          labels={'Sales': 'Sales ($)', 'Date': 'Date'})
            fig.update_traces(line=dict(width=3), selector=dict(name='Historical'))
            fig.update_traces(line=dict(dash='dash', width=3), selector=dict(name='Forecast'))
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"Error creating forecast visualization: {str(e)}")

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
            report = [
                "MACHINE LEARNING FORECASTING REPORT",
                "=" * 50,
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                f"Model Type: {model_type}",
                f"Forecast Period: {forecast_days} days",
                f"Version: {st.session_state.get('active_model_version', 'N/A')}",
                "",
                "MODEL PERFORMANCE:",
                "-" * 30,
            ]
            if 'model_metrics' in st.session_state:
                m = st.session_state.model_metrics
                report += [
                    f"Test R² Score: {m['test_r2']:.3f}",
                    f"Test MAE: ${m['test_mae']:,.2f}",
                    f"Test RMSE: ${m['test_rmse']:,.2f}",
                    f"Cross-validation Score: {m['cv_mean']:.3f} (±{m['cv_std']:.3f})",
                ]
            report += ["", "FORECAST SUMMARY:", "-" * 30]
            if 'forecasts' in st.session_state:
                fc = st.session_state.forecasts
                report += [
                    f"Total Predicted Sales: ${fc['Predicted_Sales'].sum():,.2f}",
                    f"Average Daily Sales: ${fc['Predicted_Sales'].mean():,.2f}",
                    f"Peak Sales Date: {fc.loc[fc['Predicted_Sales'].idxmax(), 'Date'].strftime('%Y-%m-%d')}",
                ]
            st.download_button(
                label="Download Model Report",
                data="\n".join(report),
                file_name=f"ml_forecast_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )

# ── Sidebar status ────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.subheader("ML Model Status")
if 'ml_model' in st.session_state:
    st.sidebar.success("✅ Model trained")
    if 'model_metrics' in st.session_state:
        metrics = st.session_state.model_metrics
        st.sidebar.write(f"**Accuracy:** {metrics['test_r2']:.3f}")
    active_ver = st.session_state.get("active_model_version", "")
    if active_ver:
        st.sidebar.write(f"**Version:** {active_ver}")
else:
    st.sidebar.warning("⚠️ Model not trained")

if 'forecasts' in st.session_state:
    st.sidebar.success("✅ Forecasts generated")
    st.sidebar.write(f"**Period:** {forecast_days} days")
else:
    st.sidebar.info("ℹ️ No forecasts generated")

total_versions = len(model_registry.list_models())
st.sidebar.write(f"**Saved versions:** {total_versions}")
