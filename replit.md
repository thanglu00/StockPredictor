# WMS - Warehouse Management System

## Overview

This is a comprehensive Warehouse Management System (WMS) built with Streamlit, featuring role-based authentication, ML-powered demand forecasting, inventory optimization, what-if simulation, and a full audit trail. Designed for thesis presentation with a professional multi-user interface.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit web application framework
- **Layout**: Multi-page application with navigation sidebar
- **Visualization**: Plotly for interactive charts and graphs
- **State Management**: Streamlit session state for data persistence across pages

### Backend Architecture
- **Data Processing**: Custom DataProcessor class for data cleaning and standardization
- **Machine Learning**: MLForecaster class supporting multiple algorithms (Random Forest, Gradient Boosting, Linear Regression)
- **Visualization Engine**: DashboardVisualizations class for standardized chart creation
- **File Handling**: Support for Excel (.xlsx, .xls) and CSV file uploads

### Data Storage Solutions
- **In-Memory Storage**: Uses Streamlit session state for temporary data storage
- **File-Based Input**: Accepts Excel and CSV files for data import
- **No Persistent Database**: Currently operates without a permanent database backend

## ML Pipeline (NB1+NB2+NB3 approach)

### Two-Stage Promotional Forecasting
- **NB1 (Data Prep)**: `DataProcessor.explode_to_sku_level()` maps category names → individual SKUs using breadcrumb parsing + `reviews_count` weighting. `engineer_sku_features()` adds time features, lag features (7/30 day), rolling mean, and promotional flags (Black Friday, Holiday Sale, etc.)
- **NB2 (Training)**: `PromoForecaster` in `utils/ml_models.py` implements temporal split (no random shuffling). Stage 1: promotional classification (RF/GB/LogReg). Stage 2: quantity regression on promotional records only (RF/GB/LR/Ridge).
- **NB3 (Evaluation)**: Confusion matrix, business impact (TP/FP/FN), opportunity capture rate shown in UI.
- Models saved via `model_registry.save_model(..., extra={"promo_forecaster": forecaster})`

## Key Components

### 1. Main Application (app.py)
- Entry point with navigation and status indicators
- Session state initialization for data persistence
- Sidebar navigation with data status monitoring

### 2. Data Upload Module (pages/01_Data_Upload.py)
- File upload interface for sales data and product metadata
- Data quality validation and preview functionality
- Integration with DataProcessor for data cleaning

### 3. Inventory Dashboard (pages/02_Inventory_Dashboard.py)
- Key Performance Indicators (KPIs) display
- Real-time inventory overview with analytics
- Interactive visualizations using DashboardVisualizations utility

### 4. ML Forecasting Engine (pages/03_ML_Forecasting.py)
- Model configuration and training interface
- Support for multiple ML algorithms
- Cross-validation and performance metrics
- Model comparison and selection tools

### 5. Demand Predictions (pages/04_Demand_Predictions.py)
- Demand spike detection and analysis
- SKU management recommendations
- Predictive insights for inventory optimization

### 6. SKU Daily Forecast (pages/06_SKU_Daily_Forecast.py)
- Date picker to select any forecasted date
- SKU-level breakdown table with predicted sales & units for the selected day
- Filter by category and region
- Excel export with two sheets: SKU list + summary metadata
- Category fluctuation charts (stacked area, pie, horizontal bar) for next 7 or 30 days
- Top-SKU drill-down chart within any selected category
- Category-level Excel export with pivot table by date

### 7. Model Management (pages/05_Model_Management.py)
- Full model version registry with metadata and metrics history
- Load any saved version back into the active session
- Side-by-side comparison of two model versions (R², MAE, RMSE, CV)
- Performance trend charts across all training iterations
- Delete old versions from disk and registry

### 7. Utility Classes
- **DataProcessor**: Handles data cleaning, standardization, and feature engineering
- **MLForecaster**: Manages machine learning model training, evaluation, and prediction
- **DashboardVisualizations**: Provides standardized chart creation with consistent styling
- **model_registry**: Persistent model versioning, save/load/compare/delete operations

## Data Flow

1. **Data Ingestion**: Users upload Excel/CSV files through the Data Upload page
2. **Data Processing**: DataProcessor cleans and standardizes the uploaded data
3. **Feature Engineering**: MLForecaster prepares features for machine learning
4. **Model Training**: Multiple algorithms are trained and evaluated
5. **Visualization**: DashboardVisualizations renders interactive charts and KPIs
6. **Prediction**: Trained models generate demand forecasts and recommendations

## External Dependencies

### Core Libraries
- **Streamlit**: Web application framework
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Plotly**: Interactive visualization library

### Machine Learning Stack
- **Scikit-learn**: Machine learning algorithms and utilities
  - RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
  - LinearRegression, Ridge, Lasso, ElasticNet
  - StandardScaler, LabelEncoder, MinMaxScaler
  - Model selection and evaluation tools
- **XGBoost** (v3.2): Extreme Gradient Boosting — classifier + regressor
- **LightGBM** (v4.6): Fast gradient boosting — classifier + regressor
- **CatBoost** (v1.2): Gradient boosting with categorical support — classifier + regressor

### File Processing
- **openpyxl/xlrd**: Excel file reading capabilities
- **datetime**: Date and time manipulation

## Deployment Strategy

### Current Setup
- **Platform**: Designed for Replit deployment
- **Architecture**: Single-server Streamlit application
- **Data Persistence**: Session-based (temporary)

### Scalability Considerations
- Currently uses in-memory storage via Streamlit session state
- File uploads processed synchronously
- No authentication or user management system
- Single-user focused design

### Potential Enhancements
- Database integration for persistent storage
- Multi-user support with authentication
- API endpoints for external integrations
- Cloud storage for file uploads
- Containerized deployment options

## Key Architectural Decisions

### Technology Choices
- **Streamlit over Flask/Django**: Chosen for rapid prototyping and built-in UI components
- **Plotly over Matplotlib**: Selected for interactive visualizations and better web integration
- **Scikit-learn**: Standard choice for machine learning with good documentation and community support

### Data Management
- **Session State Storage**: Provides simplicity but limits scalability
- **File-based Input**: Allows flexibility in data sources but requires manual uploads
- **In-memory Processing**: Fast performance but limited by available RAM

### ML Architecture
- **Multiple Algorithm Support**: Allows comparison and selection of best-performing models
- **Feature Engineering Pipeline**: Automated preprocessing for consistent model input
- **Cross-validation**: Ensures robust model evaluation and prevents overfitting