import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class MLForecaster:
    """
    Machine Learning forecasting system for warehouse demand prediction
    Supports multiple algorithms and automated model selection
    """
    
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.scaler = None
        self.feature_names = None
        self.target_name = None
        self.model_performance = {}
        self.training_log = []
    
    def log_step(self, message):
        """Log training steps"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.training_log.append(f"[{timestamp}] {message}")
    
    def prepare_features(self, data, target_column='Total Sales'):
        """
        Prepare features for machine learning
        """
        try:
            self.log_step("Starting feature preparation")
            
            # Make a copy of the data
            feature_data = data.copy()
            
            # Handle missing values
            initial_missing = feature_data.isnull().sum().sum()
            feature_data = feature_data.fillna(0)
            self.log_step(f"Filled {initial_missing} missing values with 0")
            
            # Encode categorical variables
            categorical_columns = feature_data.select_dtypes(include=['object']).columns
            label_encoders = {}
            
            for col in categorical_columns:
                if col != 'Invoice Date':  # Skip date columns
                    try:
                        le = LabelEncoder()
                        feature_data[f'{col}_encoded'] = le.fit_transform(feature_data[col].astype(str))
                        label_encoders[col] = le
                        self.log_step(f"Encoded categorical column: {col}")
                    except Exception as e:
                        self.log_step(f"Warning: Could not encode {col}: {str(e)}")
            
            # Select numeric features
            numeric_columns = feature_data.select_dtypes(include=[np.number]).columns.tolist()
            
            # Remove target from features
            if target_column in numeric_columns:
                features = [col for col in numeric_columns if col != target_column]
                target = feature_data[target_column]
            else:
                raise ValueError(f"Target column '{target_column}' not found in data")
            
            # Create feature matrix
            X = feature_data[features]
            y = target
            
            self.feature_names = features
            self.target_name = target_column
            
            self.log_step(f"Feature preparation completed. Shape: {X.shape}")
            return X, y, label_encoders
            
        except Exception as e:
            self.log_step(f"Error in feature preparation: {str(e)}")
            raise
    
    def train_models(self, X, y, test_size=0.2, cv_folds=5):
        """
        Train multiple ML models and compare performance
        """
        try:
            self.log_step("Starting model training")
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            
            # Scale features
            self.scaler = StandardScaler()
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Define models to train
            model_configs = {
                'Random Forest': {
                    'model': RandomForestRegressor(n_estimators=100, random_state=42),
                    'params': {
                        'n_estimators': [50, 100, 200],
                        'max_depth': [10, 20, None],
                        'min_samples_split': [2, 5, 10]
                    }
                },
                'Gradient Boosting': {
                    'model': GradientBoostingRegressor(n_estimators=100, random_state=42),
                    'params': {
                        'n_estimators': [50, 100, 200],
                        'learning_rate': [0.01, 0.1, 0.2],
                        'max_depth': [3, 5, 7]
                    }
                },
                'Linear Regression': {
                    'model': LinearRegression(),
                    'params': {}
                },
                'Ridge Regression': {
                    'model': Ridge(random_state=42),
                    'params': {
                        'alpha': [0.1, 1.0, 10.0, 100.0]
                    }
                }
            }
            
            best_score = -np.inf
            
            # Train each model
            for model_name, config in model_configs.items():
                try:
                    self.log_step(f"Training {model_name}")
                    
                    model = config['model']
                    params = config['params']
                    
                    # Use GridSearchCV if parameters are specified
                    if params:
                        grid_search = GridSearchCV(
                            model, params, cv=cv_folds, scoring='r2', n_jobs=-1
                        )
                        grid_search.fit(X_train_scaled, y_train)
                        best_model = grid_search.best_estimator_
                        self.log_step(f"Best parameters for {model_name}: {grid_search.best_params_}")
                    else:
                        best_model = model
                        best_model.fit(X_train_scaled, y_train)
                    
                    # Make predictions
                    y_pred_train = best_model.predict(X_train_scaled)
                    y_pred_test = best_model.predict(X_test_scaled)
                    
                    # Calculate metrics
                    metrics = self.calculate_metrics(y_train, y_pred_train, y_test, y_pred_test)
                    
                    # Cross-validation
                    cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=cv_folds, scoring='r2')
                    metrics['cv_mean'] = cv_scores.mean()
                    metrics['cv_std'] = cv_scores.std()
                    
                    # Store model and performance
                    self.models[model_name] = best_model
                    self.model_performance[model_name] = metrics
                    
                    # Track best model
                    if metrics['test_r2'] > best_score:
                        best_score = metrics['test_r2']
                        self.best_model = best_model
                        self.best_model_name = model_name
                    
                    self.log_step(f"{model_name} - Test R²: {metrics['test_r2']:.3f}")
                    
                except Exception as e:
                    self.log_step(f"Error training {model_name}: {str(e)}")
                    continue
            
            if self.best_model is not None:
                self.log_step(f"Best model: {self.best_model_name} (R²: {best_score:.3f})")
            else:
                raise ValueError("No models were successfully trained")
            
            return X_test, y_test, self.scaler.transform(X_test)
            
        except Exception as e:
            self.log_step(f"Error in model training: {str(e)}")
            raise
    
    def calculate_metrics(self, y_train, y_pred_train, y_test, y_pred_test):
        """
        Calculate comprehensive performance metrics
        """
        metrics = {}
        
        # Training metrics
        metrics['train_mae'] = mean_absolute_error(y_train, y_pred_train)
        metrics['train_rmse'] = np.sqrt(mean_squared_error(y_train, y_pred_train))
        metrics['train_r2'] = r2_score(y_train, y_pred_train)
        
        # Test metrics
        metrics['test_mae'] = mean_absolute_error(y_test, y_pred_test)
        metrics['test_rmse'] = np.sqrt(mean_squared_error(y_test, y_pred_test))
        metrics['test_r2'] = r2_score(y_test, y_pred_test)
        
        # Additional metrics
        try:
            metrics['train_mape'] = mean_absolute_percentage_error(y_train, y_pred_train)
            metrics['test_mape'] = mean_absolute_percentage_error(y_test, y_pred_test)
        except:
            metrics['train_mape'] = 0
            metrics['test_mape'] = 0
        
        # Overfitting indicator
        metrics['overfitting_ratio'] = metrics['train_r2'] - metrics['test_r2']
        
        return metrics
    
    def generate_forecasts(self, data, forecast_days=30):
        """
        Generate demand forecasts for future periods
        """
        try:
            if self.best_model is None:
                raise ValueError("No trained model available. Please train a model first.")
            
            self.log_step(f"Generating {forecast_days}-day forecast")
            
            # Get the last date from the data
            if 'Invoice Date' in data.columns:
                last_date = pd.to_datetime(data['Invoice Date']).max()
            else:
                last_date = datetime.now()
            
            # Create future dates
            future_dates = pd.date_range(
                start=last_date + timedelta(days=1),
                periods=forecast_days,
                freq='D'
            )
            
            # Create future feature matrix
            future_features = self.create_future_features(data, future_dates)
            
            # Scale features
            future_features_scaled = self.scaler.transform(future_features)
            
            # Generate predictions
            predictions = self.best_model.predict(future_features_scaled)
            
            # Create forecast DataFrame
            forecast_df = pd.DataFrame({
                'Date': future_dates,
                'Predicted_Sales': predictions
            })
            
            # Add confidence intervals (approximate)
            forecast_df['Lower_Bound'] = predictions * 0.8
            forecast_df['Upper_Bound'] = predictions * 1.2
            
            self.log_step(f"Forecast generation completed")
            return forecast_df
            
        except Exception as e:
            self.log_step(f"Error generating forecasts: {str(e)}")
            raise
    
    def create_future_features(self, historical_data, future_dates):
        """
        Create feature matrix for future dates
        """
        try:
            # Create base future DataFrame
            future_df = pd.DataFrame({'Invoice Date': future_dates})
            
            # Add date-based features
            future_df['Year'] = future_df['Invoice Date'].dt.year
            future_df['Month'] = future_df['Invoice Date'].dt.month
            future_df['Day'] = future_df['Invoice Date'].dt.day
            future_df['DayOfWeek'] = future_df['Invoice Date'].dt.dayofweek
            future_df['Quarter'] = future_df['Invoice Date'].dt.quarter
            future_df['WeekOfYear'] = future_df['Invoice Date'].dt.isocalendar().week
            future_df['IsWeekend'] = future_df['DayOfWeek'].isin([5, 6]).astype(int)
            
            # For other features, use historical averages or most recent values
            for feature in self.feature_names:
                if feature not in future_df.columns:
                    if feature in historical_data.columns:
                        # Use mean for numeric features
                        if historical_data[feature].dtype in ['int64', 'float64']:
                            future_df[feature] = historical_data[feature].mean()
                        else:
                            # Use mode for categorical features
                            mode_value = historical_data[feature].mode()
                            if len(mode_value) > 0:
                                future_df[feature] = mode_value[0]
                            else:
                                future_df[feature] = 0
                    else:
                        future_df[feature] = 0
            
            # Select only the features used in training
            future_features = future_df[self.feature_names].fillna(0)
            
            return future_features
            
        except Exception as e:
            self.log_step(f"Error creating future features: {str(e)}")
            raise
    
    def detect_demand_spikes(self, forecast_df, threshold_multiplier=1.5):
        """
        Detect demand spikes in forecasted data
        """
        try:
            self.log_step("Detecting demand spikes")
            
            # Calculate moving average
            forecast_df['Moving_Avg_7'] = forecast_df['Predicted_Sales'].rolling(
                window=7, center=True, min_periods=1
            ).mean()
            
            # Define spike threshold
            forecast_df['Spike_Threshold'] = forecast_df['Moving_Avg_7'] * threshold_multiplier
            
            # Identify spikes
            forecast_df['Is_Spike'] = forecast_df['Predicted_Sales'] > forecast_df['Spike_Threshold']
            
            # Calculate spike intensity
            forecast_df['Spike_Intensity'] = np.where(
                forecast_df['Is_Spike'],
                (forecast_df['Predicted_Sales'] / forecast_df['Moving_Avg_7'] - 1) * 100,
                0
            )
            
            spike_count = forecast_df['Is_Spike'].sum()
            self.log_step(f"Detected {spike_count} potential demand spikes")
            
            return forecast_df
            
        except Exception as e:
            self.log_step(f"Error detecting spikes: {str(e)}")
            return forecast_df
    
    def calculate_inventory_recommendations(self, forecast_df, safety_stock_multiplier=1.2):
        """
        Calculate inventory recommendations based on forecasts
        """
        try:
            self.log_step("Calculating inventory recommendations")
            
            # Base recommendation on predicted sales
            forecast_df['Recommended_Stock'] = forecast_df['Predicted_Sales'] * safety_stock_multiplier
            
            # Increase recommendations for spike days
            forecast_df['Recommended_Stock'] = np.where(
                forecast_df['Is_Spike'],
                forecast_df['Recommended_Stock'] * 1.5,
                forecast_df['Recommended_Stock']
            )
            
            # Add action recommendations
            forecast_df['Action'] = np.where(
                forecast_df['Is_Spike'],
                'INCREASE_STOCK',
                'STANDARD'
            )
            
            # Add priority levels
            high_priority = forecast_df['Predicted_Sales'] > forecast_df['Predicted_Sales'].quantile(0.8)
            medium_priority = forecast_df['Predicted_Sales'] > forecast_df['Predicted_Sales'].quantile(0.6)
            
            forecast_df['Priority'] = np.where(
                high_priority, 'HIGH',
                np.where(medium_priority, 'MEDIUM', 'LOW')
            )
            
            self.log_step("Inventory recommendations calculated")
            return forecast_df
            
        except Exception as e:
            self.log_step(f"Error calculating recommendations: {str(e)}")
            return forecast_df
    
    def get_model_summary(self):
        """
        Get a summary of all trained models
        """
        if not self.model_performance:
            return "No models have been trained yet."
        
        summary = []
        summary.append("MODEL PERFORMANCE SUMMARY")
        summary.append("=" * 40)
        
        for model_name, metrics in self.model_performance.items():
            summary.append(f"\n{model_name}:")
            summary.append("-" * len(model_name))
            summary.append(f"  Test R²: {metrics['test_r2']:.3f}")
            summary.append(f"  Test MAE: ${metrics['test_mae']:,.0f}")
            summary.append(f"  Test RMSE: ${metrics['test_rmse']:,.0f}")
            summary.append(f"  CV Score: {metrics['cv_mean']:.3f} (±{metrics['cv_std']:.3f})")
            summary.append(f"  Overfitting: {metrics['overfitting_ratio']:.3f}")
        
        if self.best_model is not None:
            summary.append(f"\nBest Model: {self.best_model_name}")
        
        return "\n".join(summary)
    
    def get_feature_importance(self, top_n=15):
        """
        Get feature importance for the best model (if available)
        """
        if self.best_model is None:
            return None
        
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
            feature_importance_df = pd.DataFrame({
                'Feature': self.feature_names,
                'Importance': importances
            }).sort_values('Importance', ascending=False).head(top_n)
            
            return feature_importance_df
        else:
            return None
    
    def save_model(self, filepath):
        """
        Save the trained model and scaler
        """
        try:
            import joblib
            
            model_data = {
                'best_model': self.best_model,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'target_name': self.target_name,
                'model_performance': self.model_performance,
                'best_model_name': getattr(self, 'best_model_name', None)
            }
            
            joblib.dump(model_data, filepath)
            self.log_step(f"Model saved to {filepath}")
            return True
            
        except Exception as e:
            self.log_step(f"Error saving model: {str(e)}")
            return False
    
    def load_model(self, filepath):
        """
        Load a saved model and scaler
        """
        try:
            import joblib
            
            model_data = joblib.load(filepath)
            
            self.best_model = model_data['best_model']
            self.scaler = model_data['scaler']
            self.feature_names = model_data['feature_names']
            self.target_name = model_data['target_name']
            self.model_performance = model_data['model_performance']
            self.best_model_name = model_data.get('best_model_name', 'Unknown')
            
            self.log_step(f"Model loaded from {filepath}")
            return True
            
        except Exception as e:
            self.log_step(f"Error loading model: {str(e)}")
            return False
