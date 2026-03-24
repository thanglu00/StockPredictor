import pandas as pd
import numpy as np
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    RandomForestClassifier, GradientBoostingClassifier,
    ExtraTreesRegressor, ExtraTreesClassifier,
    AdaBoostRegressor, AdaBoostClassifier,
    BaggingRegressor, BaggingClassifier,
)
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, LinearSVC
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    f1_score, precision_score, recall_score, accuracy_score, roc_auc_score
)
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Optional boosting libraries — imported lazily so missing installs don't crash
try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    import lightgbm as lgb
    _HAS_LGB = True
except ImportError:
    _HAS_LGB = False

try:
    import catboost as cb
    _HAS_CB = True
except ImportError:
    _HAS_CB = False


# =============================================================================
# ORIGINAL MLForecaster (kept for backward compat with model registry)
# =============================================================================

class MLForecaster:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.scaler = None
        self.feature_names = None
        self.target_name = None
        self.model_performance = {}
        self.training_log = []

    def log_step(self, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.training_log.append(f"[{timestamp}] {message}")

    def prepare_features(self, data, target_column='Total Sales'):
        try:
            self.log_step("Starting feature preparation")
            feature_data = data.copy()
            feature_data = feature_data.fillna(0)

            categorical_columns = feature_data.select_dtypes(include=['object']).columns
            label_encoders = {}
            for col in categorical_columns:
                if col != 'Invoice Date':
                    try:
                        le = LabelEncoder()
                        feature_data[f'{col}_encoded'] = le.fit_transform(feature_data[col].astype(str))
                        label_encoders[col] = le
                    except Exception:
                        pass

            numeric_columns = feature_data.select_dtypes(include=[np.number]).columns.tolist()
            if target_column in numeric_columns:
                features = [col for col in numeric_columns if col != target_column]
                target = feature_data[target_column]
            else:
                raise ValueError(f"Target column '{target_column}' not found in data")

            X = feature_data[features]
            y = target
            self.feature_names = features
            self.target_name = target_column
            return X, y, label_encoders
        except Exception as e:
            self.log_step(f"Error: {str(e)}")
            raise

    def calculate_metrics(self, y_train, y_pred_train, y_test, y_pred_test):
        metrics = {}
        metrics['train_mae'] = mean_absolute_error(y_train, y_pred_train)
        metrics['train_rmse'] = float(np.sqrt(mean_squared_error(y_train, y_pred_train)))
        metrics['train_r2'] = float(r2_score(y_train, y_pred_train))
        metrics['test_mae'] = mean_absolute_error(y_test, y_pred_test)
        metrics['test_rmse'] = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))
        metrics['test_r2'] = float(r2_score(y_test, y_pred_test))
        try:
            from sklearn.metrics import mean_absolute_percentage_error
            metrics['train_mape'] = float(mean_absolute_percentage_error(y_train, y_pred_train))
            metrics['test_mape'] = float(mean_absolute_percentage_error(y_test, y_pred_test))
        except:
            metrics['train_mape'] = 0
            metrics['test_mape'] = 0
        metrics['overfitting_ratio'] = metrics['train_r2'] - metrics['test_r2']
        return metrics

    def get_feature_importance(self, top_n=15):
        if self.best_model is None:
            return None
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
            return pd.DataFrame({
                'Feature': self.feature_names,
                'Importance': importances
            }).sort_values('Importance', ascending=False).head(top_n)
        return None

    def save_model(self, filepath):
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
            return True
        except Exception as e:
            self.log_step(f"Error saving: {str(e)}")
            return False

    def load_model(self, filepath):
        try:
            import joblib
            model_data = joblib.load(filepath)
            self.best_model = model_data['best_model']
            self.scaler = model_data['scaler']
            self.feature_names = model_data['feature_names']
            self.target_name = model_data['target_name']
            self.model_performance = model_data['model_performance']
            self.best_model_name = model_data.get('best_model_name', 'Unknown')
            return True
        except Exception as e:
            self.log_step(f"Error loading: {str(e)}")
            return False

    def generate_forecasts(self, data, forecast_days=30):
        if self.best_model is None:
            raise ValueError("No trained model available.")
        if 'Invoice Date' in data.columns:
            last_date = pd.to_datetime(data['Invoice Date']).max()
        else:
            last_date = datetime.now()
        future_dates = pd.date_range(
            start=last_date + timedelta(days=1), periods=forecast_days, freq='D'
        )
        future_df = pd.DataFrame({'Invoice Date': future_dates})
        future_df['Year'] = future_df['Invoice Date'].dt.year
        future_df['Month'] = future_df['Invoice Date'].dt.month
        future_df['Day'] = future_df['Invoice Date'].dt.day
        future_df['DayOfWeek'] = future_df['Invoice Date'].dt.dayofweek
        future_df['Quarter'] = future_df['Invoice Date'].dt.quarter

        for feature in self.feature_names:
            if feature not in future_df.columns:
                if feature in data.columns:
                    if data[feature].dtype in ['int64', 'float64']:
                        future_df[feature] = data[feature].mean()
                    else:
                        mode_value = data[feature].mode()
                        future_df[feature] = mode_value[0] if len(mode_value) > 0 else 0
                else:
                    future_df[feature] = 0

        X_future = future_df[self.feature_names].fillna(0)
        if self.scaler:
            X_future = self.scaler.transform(X_future)
        predictions = self.best_model.predict(X_future)

        return pd.DataFrame({
            'Date': future_dates,
            'Predicted_Sales': predictions,
            'Lower_Bound': predictions * 0.8,
            'Upper_Bound': predictions * 1.2
        })


# =============================================================================
# NEW: PromoForecaster — Two-Stage Promotional Forecasting (NB2 approach)
# =============================================================================

class PromoForecaster:
    """
    Two-stage promotional forecasting:
      Stage 1: Classify if a SKU-day is promotional (Classifier)
      Stage 2: Predict units_sold for promotional SKU-days (Regressor)

    Implements temporal split (not random) as per NB2.
    Uses sklearn only (no XGBoost/CatBoost required).
    """

    # ── Feature columns matching NB2 Section 3 ──────────────────────────────
    # NB2 EXCLUDE_COLS = ['date','sku_id','product_name','units_sold','is_promotional',
    #   'year_month','event_name','invoice_date','sales_id','retailer_id','url','source',
    #   'source_website','crawled_at','description','images','availability',
    #   'product_name_clean','breadcrumbs','is_active','is_event']
    #
    # CRITICAL: 'event_name' MUST NOT be a feature — it directly encodes the
    # is_promotional label ('Regular'→0, 'Black Friday...'→1), causing data leakage.
    #
    # NB2 CATEGORICAL_FEATURES includes year/month/day_of_week/quarter as categorical.
    CATEGORICAL_COLS = [
        'category_group', 'sales_method', 'region', 'state', 'city',
        'retailer', 'color', 'brand', 'category',
        # Time features — treated as categorical per NB2 Section 3
        'year', 'month', 'day_of_week', 'quarter',
    ]

    NUMERICAL_COLS = [
        # Remaining temporal features (not categorical in NB2)
        'day', 'is_weekend', 'season',
        # Price / discount
        'price_per_unit', 'selling_price', 'original_price', 'discount_rate',
        # Product signals
        'reviews_count', 'average_rating',
        # Historical demand signals
        'historical_sales', 'sales_lag_7', 'sales_lag_30', 'rolling_7',
        'sku_active_flag',
    ]

    def __init__(self):
        self.cls_model = None
        self.reg_model = None
        self.cls_scaler = StandardScaler()
        self.reg_scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_cols = []
        self.cat_cols_used = []
        self.num_cols_used = []
        self.cls_needs_scale = False
        self.reg_needs_scale = False
        self.cls_algorithm = None
        self.reg_algorithm = None
        self.cls_metrics = {}
        self.reg_metrics = {}
        self.training_log = []

    def log(self, msg):
        self.training_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

    # ── Feature preparation ──────────────────────────────────────────────────

    def _get_available_cols(self, df):
        cat_cols = [c for c in self.CATEGORICAL_COLS if c in df.columns]
        num_cols = [c for c in self.NUMERICAL_COLS if c in df.columns]
        return cat_cols, num_cols

    def _encode_features(self, df, cat_cols, fit=True):
        """Label-encode categoricals, return encoded array"""
        df_enc = df.copy()
        for col in cat_cols:
            if col not in df_enc.columns:
                df_enc[col] = 'Unknown'
            df_enc[col] = df_enc[col].fillna('Unknown').astype(str)
            if fit:
                le = LabelEncoder()
                df_enc[col] = le.fit_transform(df_enc[col])
                self.label_encoders[col] = le
            else:
                le = self.label_encoders.get(col)
                if le:
                    df_enc[col] = df_enc[col].map(
                        lambda x, le=le: le.transform([x])[0] if x in le.classes_ else -1
                    )
                else:
                    df_enc[col] = 0
        return df_enc

    def build_feature_matrix(self, df, fit_encoders=True):
        """Build X, y_cls, y_reg from feature-engineered DataFrame"""
        cat_cols, num_cols = self._get_available_cols(df)
        self.cat_cols_used = cat_cols
        self.num_cols_used = num_cols
        self.feature_cols = cat_cols + num_cols

        df_enc = self._encode_features(df, cat_cols, fit=fit_encoders)

        for col in num_cols:
            df_enc[col] = pd.to_numeric(df_enc[col], errors='coerce').fillna(0)

        X = df_enc[self.feature_cols].values.astype(float)
        y_cls = df['is_promotional'].values.astype(int) if 'is_promotional' in df.columns else None
        y_reg = df['units_sold'].values.astype(float) if 'units_sold' in df.columns else None

        self.log(f"Feature matrix: {X.shape}, cat={len(cat_cols)}, num={len(num_cols)}")
        return X, y_cls, y_reg

    # ── Temporal split ───────────────────────────────────────────────────────

    def temporal_split(self, df, train_ratio=0.70, val_ratio=0.15):
        """
        Sort by [sku_id, date] then split by DATE CUTOFF — matches NB2 Section 2.
        Uses date-based boundaries (not index-based) so records with the same date
        are never split across different sets (prevents boundary data leakage).
        Verifies both promotional classes exist in training set.
        """
        if 'date' not in df.columns:
            raise ValueError("Column 'date' not found for temporal split")

        # Sort by [sku_id, date] exactly as NB2 does
        sort_cols = ['sku_id', 'date'] if 'sku_id' in df.columns else ['date']
        df_sorted = df.sort_values(sort_cols).reset_index(drop=True)

        # Find date-based cutoffs (not index-based) to avoid splitting the same date
        unique_dates = df_sorted['date'].sort_values().unique()
        n_dates = len(unique_dates)
        train_cutoff_date = unique_dates[int(n_dates * train_ratio)]
        val_cutoff_date   = unique_dates[int(n_dates * (train_ratio + val_ratio))]

        train_df = df_sorted[df_sorted['date'] <  train_cutoff_date].copy()
        val_df   = df_sorted[(df_sorted['date'] >= train_cutoff_date) &
                             (df_sorted['date'] <  val_cutoff_date)].copy()
        test_df  = df_sorted[df_sorted['date'] >= val_cutoff_date].copy()

        # Class balance check — matches NB2 Section 2 fatal check
        if 'is_promotional' in train_df.columns:
            train_classes = train_df['is_promotional'].nunique()
            if train_classes < 2:
                raise ValueError(
                    "Training set has only one class in is_promotional. "
                    "Adjust train_ratio or check promotional period definitions."
                )

        self.log(
            f"Temporal split (date-based): train={len(train_df):,} "
            f"({train_df['date'].min().date()} → {train_df['date'].max().date()}), "
            f"val={len(val_df):,}, test={len(test_df):,}"
        )
        return train_df, val_df, test_df

    # ── Stage 1: Classification ──────────────────────────────────────────────

    # ── Supported algorithm lists (used by UI dropdowns) ─────────────────────
    CLS_ALGORITHMS = [
        'Random Forest',
        'Gradient Boosting',
        'XGBoost',
        'LightGBM',
        'CatBoost',
        'Extra Trees',
        'AdaBoost',
        'Bagging',
        'Decision Tree',
        'K-Nearest Neighbors',
        'Logistic Regression',
    ]
    REG_ALGORITHMS = [
        'Random Forest',
        'Gradient Boosting',
        'XGBoost',
        'LightGBM',
        'CatBoost',
        'Extra Trees',
        'AdaBoost',
        'Bagging',
        'Decision Tree',
        'Linear Regression',
        'Ridge Regression',
        'Lasso Regression',
        'ElasticNet',
        'K-Nearest Neighbors',
    ]

    # ── Hyperparameter search spaces for auto-tuning ─────────────────────────
    _TUNE_SPACES_CLS = {
        'Random Forest': {
            'n_estimators':     [100, 150, 200, 300, 400],
            'max_depth':        [8, 10, 12, 15, 20],
            'min_samples_split':[2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features':     ['sqrt', 'log2'],
        },
        'Gradient Boosting': {
            'n_estimators':     [100, 150, 200, 300],
            'max_depth':        [3, 5, 7, 9],
            'learning_rate':    [0.01, 0.05, 0.1, 0.2],
            'subsample':        [0.7, 0.8, 0.9, 1.0],
            'min_samples_split':[2, 5, 10],
        },
        'XGBoost': {
            'n_estimators':     [100, 200, 300, 400],
            'max_depth':        [4, 6, 8, 10],
            'learning_rate':    [0.01, 0.05, 0.1, 0.2],
            'subsample':        [0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
            'min_child_weight': [1, 3, 5],
            'gamma':            [0, 0.1, 0.2, 0.5],
        },
        'LightGBM': {
            'n_estimators':     [100, 200, 300, 400],
            'max_depth':        [4, 6, 8, 10],
            'learning_rate':    [0.01, 0.05, 0.1, 0.2],
            'subsample':        [0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
            'num_leaves':       [31, 50, 75, 100],
            'min_child_samples':[10, 20, 30, 50],
        },
        'CatBoost': {
            'iterations':   [200, 300, 400, 500],
            'depth':        [4, 6, 8, 10],
            'learning_rate':[0.01, 0.05, 0.1],
            'l2_leaf_reg':  [1, 3, 5, 7],
        },
        'Extra Trees': {
            'n_estimators':     [100, 150, 200, 300],
            'max_depth':        [8, 10, 12, 15],
            'min_samples_split':[2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
        },
        'Logistic Regression': {
            'C':       [0.001, 0.01, 0.1, 1.0, 10.0],
            'penalty': ['l1', 'l2'],
            'solver':  ['liblinear', 'saga'],
        },
        'Decision Tree': {
            'max_depth':        [5, 8, 10, 12, 15],
            'min_samples_split':[2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features':     ['sqrt', 'log2'],
        },
        'K-Nearest Neighbors': {
            'n_neighbors': [3, 5, 7, 10, 15],
            'weights':     ['uniform', 'distance'],
            'metric':      ['euclidean', 'manhattan'],
        },
    }

    _TUNE_SPACES_REG = {
        'Random Forest': {
            'n_estimators':     [100, 150, 200, 300, 400],
            'max_depth':        [8, 10, 12, 15, 20],
            'min_samples_split':[2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features':     ['sqrt', 'log2'],
        },
        'Gradient Boosting': {
            'n_estimators':     [100, 150, 200, 300],
            'max_depth':        [3, 5, 7, 9],
            'learning_rate':    [0.01, 0.05, 0.1, 0.2],
            'subsample':        [0.7, 0.8, 0.9, 1.0],
            'min_samples_split':[2, 5, 10],
        },
        'XGBoost': {
            'n_estimators':     [100, 200, 300, 400],
            'max_depth':        [4, 6, 8, 10],
            'learning_rate':    [0.01, 0.05, 0.1, 0.2],
            'subsample':        [0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
            'min_child_weight': [1, 3, 5],
            'reg_alpha':        [0, 0.1, 0.5, 1.0],
        },
        'LightGBM': {
            'n_estimators':     [100, 200, 300, 400],
            'max_depth':        [4, 6, 8, 10],
            'learning_rate':    [0.01, 0.05, 0.1, 0.2],
            'subsample':        [0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
            'num_leaves':       [31, 50, 75, 100],
            'min_child_samples':[10, 20, 30, 50],
        },
        'CatBoost': {
            'iterations':   [200, 300, 400, 500],
            'depth':        [4, 6, 8, 10],
            'learning_rate':[0.01, 0.05, 0.1],
            'l2_leaf_reg':  [1, 3, 5, 7],
        },
        'Extra Trees': {
            'n_estimators':     [100, 150, 200, 300],
            'max_depth':        [8, 10, 12, 15],
            'min_samples_split':[2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
        },
        'Ridge Regression': {
            'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        },
        'Lasso Regression': {
            'alpha': [0.0001, 0.001, 0.01, 0.1, 1.0],
        },
        'ElasticNet': {
            'alpha':    [0.001, 0.01, 0.1, 1.0],
            'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9],
        },
        'Decision Tree': {
            'max_depth':        [5, 8, 10, 12, 15],
            'min_samples_split':[2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
        },
        'K-Nearest Neighbors': {
            'n_neighbors': [3, 5, 7, 10, 15],
            'weights':     ['uniform', 'distance'],
            'metric':      ['euclidean', 'manhattan'],
        },
    }

    def _make_classifier(self, algorithm):
        self.cls_needs_scale = False  # default
        if algorithm == 'Random Forest':
            return RandomForestClassifier(
                n_estimators=200, max_depth=15, class_weight='balanced',
                random_state=42, n_jobs=-1
            )
        elif algorithm == 'Gradient Boosting':
            return GradientBoostingClassifier(
                n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
            )
        elif algorithm == 'XGBoost':
            if not _HAS_XGB:
                raise ImportError("xgboost not installed")
            return xgb.XGBClassifier(
                n_estimators=300, max_depth=8, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                eval_metric='logloss',
                random_state=42, n_jobs=-1, verbosity=0
            )
        elif algorithm == 'LightGBM':
            if not _HAS_LGB:
                raise ImportError("lightgbm not installed")
            return lgb.LGBMClassifier(
                n_estimators=300, max_depth=8, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                class_weight='balanced',
                random_state=42, n_jobs=-1, verbose=-1
            )
        elif algorithm == 'CatBoost':
            if not _HAS_CB:
                raise ImportError("catboost not installed")
            return cb.CatBoostClassifier(
                iterations=500, depth=8, learning_rate=0.05,
                auto_class_weights='Balanced',
                random_seed=42, verbose=0
            )
        elif algorithm == 'Extra Trees':
            return ExtraTreesClassifier(
                n_estimators=150, max_depth=12, class_weight='balanced',
                random_state=42, n_jobs=-1
            )
        elif algorithm == 'AdaBoost':
            return AdaBoostClassifier(n_estimators=100, random_state=42)
        elif algorithm == 'Bagging':
            return BaggingClassifier(n_estimators=50, random_state=42, n_jobs=-1)
        elif algorithm == 'Decision Tree':
            return DecisionTreeClassifier(
                max_depth=10, class_weight='balanced', random_state=42
            )
        elif algorithm == 'K-Nearest Neighbors':
            self.cls_needs_scale = True
            return KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
        elif algorithm == 'Logistic Regression':
            self.cls_needs_scale = True
            return LogisticRegression(
                max_iter=500, class_weight='balanced', random_state=42
            )
        else:
            return RandomForestClassifier(
                n_estimators=100, class_weight='balanced', random_state=42
            )

    def train_stage1(self, X_train, y_train, X_val, y_val, algorithm='Random Forest'):
        """Train promotional classifier. Returns val metrics dict."""
        self.cls_algorithm = algorithm
        model = self._make_classifier(algorithm)

        if self.cls_needs_scale:
            X_tr = self.cls_scaler.fit_transform(X_train)
            X_v = self.cls_scaler.transform(X_val)
        else:
            X_tr, X_v = X_train, X_val

        model.fit(X_tr, y_train)
        y_pred = model.predict(X_v)

        n_classes = len(np.unique(y_val))
        metrics = {
            'accuracy': float(accuracy_score(y_val, y_pred)),
            'precision': float(precision_score(y_val, y_pred, zero_division=0)),
            'recall': float(recall_score(y_val, y_pred, zero_division=0)),
            'f1': float(f1_score(y_val, y_pred, zero_division=0)),
        }
        if n_classes >= 2:
            try:
                metrics['auc'] = float(roc_auc_score(y_val, y_pred))
            except:
                metrics['auc'] = 0.0
        else:
            metrics['auc'] = 0.0

        self.cls_model = model
        self.cls_metrics = metrics
        self.log(f"Stage1 [{algorithm}] F1={metrics['f1']:.4f} AUC={metrics['auc']:.4f}")
        return metrics, y_pred

    # ── Stage 2: Regression ──────────────────────────────────────────────────

    def _make_regressor(self, algorithm):
        self.reg_needs_scale = False  # default
        if algorithm == 'Random Forest':
            return RandomForestRegressor(
                n_estimators=200, max_depth=15, random_state=42, n_jobs=-1
            )
        elif algorithm == 'Gradient Boosting':
            return GradientBoostingRegressor(
                n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
            )
        elif algorithm == 'XGBoost':
            if not _HAS_XGB:
                raise ImportError("xgboost not installed")
            return xgb.XGBRegressor(
                n_estimators=300, max_depth=8, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, n_jobs=-1, verbosity=0
            )
        elif algorithm == 'LightGBM':
            if not _HAS_LGB:
                raise ImportError("lightgbm not installed")
            return lgb.LGBMRegressor(
                n_estimators=300, max_depth=8, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, n_jobs=-1, verbose=-1
            )
        elif algorithm == 'CatBoost':
            if not _HAS_CB:
                raise ImportError("catboost not installed")
            return cb.CatBoostRegressor(
                iterations=500, depth=8, learning_rate=0.05,
                random_seed=42, verbose=0
            )
        elif algorithm == 'Extra Trees':
            return ExtraTreesRegressor(
                n_estimators=150, max_depth=12, random_state=42, n_jobs=-1
            )
        elif algorithm == 'AdaBoost':
            return AdaBoostRegressor(n_estimators=100, random_state=42)
        elif algorithm == 'Bagging':
            return BaggingRegressor(n_estimators=50, random_state=42, n_jobs=-1)
        elif algorithm == 'Decision Tree':
            return DecisionTreeRegressor(max_depth=10, random_state=42)
        elif algorithm == 'Linear Regression':
            self.reg_needs_scale = True
            return LinearRegression()
        elif algorithm == 'Ridge Regression':
            self.reg_needs_scale = True
            return Ridge(alpha=1.0, random_state=42)
        elif algorithm == 'Lasso Regression':
            self.reg_needs_scale = True
            return Lasso(alpha=0.1, random_state=42, max_iter=2000)
        elif algorithm == 'ElasticNet':
            self.reg_needs_scale = True
            return ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42, max_iter=2000)
        elif algorithm == 'K-Nearest Neighbors':
            self.reg_needs_scale = True
            return KNeighborsRegressor(n_neighbors=5, n_jobs=-1)
        else:
            return RandomForestRegressor(n_estimators=100, random_state=42)

    def train_stage2(self, X_train_promo, y_train_promo, X_val_promo, y_val_promo,
                     algorithm='Random Forest'):
        """Train quantity regressor on promotional records only."""
        self.reg_algorithm = algorithm

        if len(X_train_promo) == 0:
            self.log("Stage2: no promotional training data found")
            return {}, np.array([])

        model = self._make_regressor(algorithm)

        if self.reg_needs_scale:
            X_tr = self.reg_scaler.fit_transform(X_train_promo)
            X_v = self.reg_scaler.transform(X_val_promo) if len(X_val_promo) > 0 else X_val_promo
        else:
            X_tr, X_v = X_train_promo, X_val_promo

        model.fit(X_tr, y_train_promo)

        metrics = {}
        y_pred = np.array([])
        if len(X_val_promo) > 0:
            y_pred = np.maximum(model.predict(X_v), 0)
            metrics = {
                'mae': float(mean_absolute_error(y_val_promo, y_pred)),
                'rmse': float(np.sqrt(mean_squared_error(y_val_promo, y_pred))),
                'r2': float(r2_score(y_val_promo, y_pred)),
                'mape': float(np.mean(np.abs(
                    (y_val_promo - y_pred) / np.maximum(y_val_promo, 1)
                )) * 100),
                'train_mae': float(mean_absolute_error(
                    y_train_promo, np.maximum(model.predict(X_tr), 0)
                )),
                'train_r2': float(r2_score(
                    y_train_promo, np.maximum(model.predict(X_tr), 0)
                )),
            }

        self.reg_model = model
        self.reg_metrics = metrics
        self.log(f"Stage2 [{algorithm}] MAE={metrics.get('mae', 0):.4f} R2={metrics.get('r2', 0):.4f}")
        return metrics, y_pred

    # ── Full compare (train multiple models, return results DF) ─────────────

    def compare_classifiers(self, X_train, y_train, X_val, y_val):
        """Train all classifiers and return comparison DataFrame."""
        algorithms = self.CLS_ALGORITHMS
        results = []
        models = {}
        for algo in algorithms:
            try:
                m, _ = self.train_stage1(X_train, y_train, X_val, y_val, algo)
                m['Model'] = algo
                results.append(m)
                models[algo] = self.cls_model
            except Exception as e:
                self.log(f"Classifier {algo} failed: {e}")
                results.append({'Model': algo, 'f1': 0, 'accuracy': 0, 'precision': 0, 'recall': 0, 'auc': 0})

        df = pd.DataFrame(results).round(4)
        df = df.sort_values('f1', ascending=False).reset_index(drop=True)
        best = df.iloc[0]['Model']
        if best in models:
            self.cls_model = models[best]
            self.cls_algorithm = best
        return df

    def compare_regressors(self, X_train_p, y_train_p, X_val_p, y_val_p):
        """Train all regressors on promotional subset and return comparison DataFrame."""
        algorithms = self.REG_ALGORITHMS
        results = []
        models = {}
        for algo in algorithms:
            try:
                m, _ = self.train_stage2(X_train_p, y_train_p, X_val_p, y_val_p, algo)
                m['Model'] = algo
                results.append(m)
                models[algo] = self.reg_model
            except Exception as e:
                self.log(f"Regressor {algo} failed: {e}")
                results.append({'Model': algo, 'r2': 0, 'mae': 0, 'rmse': 0, 'mape': 0})

        df = pd.DataFrame(results).round(4)
        df = df.sort_values('r2', ascending=False).reset_index(drop=True)
        best = df.iloc[0]['Model']
        if best in models:
            self.reg_model = models[best]
            self.reg_algorithm = best
        return df

    # ── Auto-tuning (Temporal-aware RandomizedSearch) ────────────────────────

    def _build_model_with_params(self, algorithm, stage, params):
        """Build a model instance with specific hyperparameters for tuning."""
        p = {k: (v.item() if hasattr(v, 'item') else v) for k, v in params.items()}
        if algorithm == 'Random Forest':
            if stage == 'cls':
                return RandomForestClassifier(random_state=42, n_jobs=-1, class_weight='balanced', **p)
            return RandomForestRegressor(random_state=42, n_jobs=-1, **p)
        elif algorithm == 'Gradient Boosting':
            if stage == 'cls':
                return GradientBoostingClassifier(random_state=42, **p)
            return GradientBoostingRegressor(random_state=42, **p)
        elif algorithm == 'XGBoost':
            if not _HAS_XGB: raise ImportError("xgboost not installed")
            if stage == 'cls':
                return xgb.XGBClassifier(random_state=42, n_jobs=-1,
                                         eval_metric='logloss', verbosity=0, **p)
            return xgb.XGBRegressor(random_state=42, n_jobs=-1, verbosity=0, **p)
        elif algorithm == 'LightGBM':
            if not _HAS_LGB: raise ImportError("lightgbm not installed")
            if stage == 'cls':
                return lgb.LGBMClassifier(random_state=42, n_jobs=-1,
                                          class_weight='balanced', verbose=-1, **p)
            return lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1, **p)
        elif algorithm == 'CatBoost':
            if not _HAS_CB: raise ImportError("catboost not installed")
            if stage == 'cls':
                return cb.CatBoostClassifier(random_seed=42, verbose=0,
                                             auto_class_weights='Balanced', **p)
            return cb.CatBoostRegressor(random_seed=42, verbose=0, **p)
        elif algorithm == 'Extra Trees':
            if stage == 'cls':
                return ExtraTreesClassifier(random_state=42, n_jobs=-1, class_weight='balanced', **p)
            return ExtraTreesRegressor(random_state=42, n_jobs=-1, **p)
        elif algorithm == 'Decision Tree':
            if stage == 'cls':
                return DecisionTreeClassifier(random_state=42, class_weight='balanced', **p)
            return DecisionTreeRegressor(random_state=42, **p)
        elif algorithm == 'Logistic Regression':
            return LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000, **p)
        elif algorithm == 'Ridge Regression':
            return Ridge(**p)
        elif algorithm == 'Lasso Regression':
            return Lasso(max_iter=2000, **p)
        elif algorithm == 'ElasticNet':
            return ElasticNet(max_iter=2000, **p)
        elif algorithm == 'K-Nearest Neighbors':
            if stage == 'cls':
                return KNeighborsClassifier(n_jobs=-1, **p)
            return KNeighborsRegressor(n_jobs=-1, **p)
        else:
            if stage == 'cls':
                return RandomForestClassifier(random_state=42, **p)
            return RandomForestRegressor(random_state=42, **p)

    def tune_stage1(self, X_tr, y_tr, X_v, y_v,
                    algorithm=None, n_iter=20, progress_cb=None):
        """
        Temporal-aware random hyperparameter search for Stage 1 classifier.
        Respects train/val temporal ordering (no cross-validation).
        Optimizes F1 score.
        Returns (best_params_dict, results_DataFrame).
        """
        algo = algorithm or self.cls_algorithm or 'Random Forest'
        space = self._TUNE_SPACES_CLS.get(algo)
        if not space:
            self.log(f"No tune space for classifier '{algo}'")
            return {}, pd.DataFrame()

        needs_scale = algo in ('Logistic Regression', 'K-Nearest Neighbors')
        rng = np.random.RandomState(42)
        results, best_f1, best_model, best_params = [], -1, None, {}

        for i in range(n_iter):
            params = {k: rng.choice(v) for k, v in space.items()}
            try:
                model = self._build_model_with_params(algo, 'cls', params)
                if needs_scale:
                    scaler_tmp = StandardScaler()
                    Xtr_s = scaler_tmp.fit_transform(X_tr)
                    Xv_s  = scaler_tmp.transform(X_v)
                else:
                    Xtr_s, Xv_s = X_tr, X_v

                model.fit(Xtr_s, y_tr)
                y_pred = model.predict(Xv_s)

                f1  = float(f1_score(y_v, y_pred, zero_division=0))
                acc = float(accuracy_score(y_v, y_pred))
                pre = float(precision_score(y_v, y_pred, zero_division=0))
                rec = float(recall_score(y_v, y_pred, zero_division=0))
                try:
                    auc = float(roc_auc_score(y_v, y_pred))
                except Exception:
                    auc = 0.0

                row = {'Iteration': i + 1, 'F1': f1, 'Accuracy': acc,
                       'Precision': pre, 'Recall': rec, 'AUC': auc}
                row.update({f'param_{k}': v for k, v in params.items()})
                results.append(row)

                if f1 > best_f1:
                    best_f1, best_model, best_params = f1, model, params
                    if needs_scale:
                        self.cls_scaler = scaler_tmp
                        self.cls_needs_scale = True

            except Exception as e:
                self.log(f"Stage1 tune iter {i+1} [{algo}] failed: {e}")

            if progress_cb:
                progress_cb(i + 1, n_iter)

        if best_model is not None:
            self.cls_model = best_model
            self.cls_metrics['f1'] = best_f1
            self.log(f"Stage1 auto-tune [{algo}]: best F1={best_f1:.4f}, params={best_params}")

        df = pd.DataFrame(results).round(4) if results else pd.DataFrame()
        if len(df) > 0:
            df = df.sort_values('F1', ascending=False).reset_index(drop=True)
        return best_params, df

    def tune_stage2(self, X_tr, y_tr, X_v, y_v,
                    algorithm=None, n_iter=20, progress_cb=None):
        """
        Temporal-aware random hyperparameter search for Stage 2 regressor.
        Trained only on promotional records. Optimizes R² score.
        Returns (best_params_dict, results_DataFrame).
        """
        algo = algorithm or self.reg_algorithm or 'Random Forest'
        space = self._TUNE_SPACES_REG.get(algo)
        if not space:
            self.log(f"No tune space for regressor '{algo}'")
            return {}, pd.DataFrame()

        if len(X_tr) == 0:
            self.log("Stage2 tune: no promotional training data")
            return {}, pd.DataFrame()

        needs_scale = algo in ('Linear Regression', 'Ridge Regression',
                               'Lasso Regression', 'ElasticNet', 'K-Nearest Neighbors')
        rng = np.random.RandomState(42)
        results, best_r2, best_model, best_params = [], -np.inf, None, {}

        for i in range(n_iter):
            params = {k: rng.choice(v) for k, v in space.items()}
            try:
                model = self._build_model_with_params(algo, 'reg', params)
                if needs_scale:
                    scaler_tmp = StandardScaler()
                    Xtr_s = scaler_tmp.fit_transform(X_tr)
                    Xv_s  = scaler_tmp.transform(X_v) if len(X_v) > 0 else X_v
                else:
                    Xtr_s, Xv_s = X_tr, X_v

                model.fit(Xtr_s, y_tr)

                metrics_row = {'Iteration': i + 1, 'R2': 0.0, 'MAE': 0.0, 'RMSE': 0.0, 'MAPE': 0.0}
                if len(X_v) > 0:
                    y_pred = np.maximum(model.predict(Xv_s), 0)
                    r2   = float(r2_score(y_v, y_pred))
                    mae  = float(mean_absolute_error(y_v, y_pred))
                    rmse = float(np.sqrt(mean_squared_error(y_v, y_pred)))
                    mape = float(np.mean(np.abs((y_v - y_pred) / np.maximum(y_v, 1))) * 100)
                    metrics_row.update({'R2': r2, 'MAE': mae, 'RMSE': rmse, 'MAPE': mape})
                    if r2 > best_r2:
                        best_r2, best_model, best_params = r2, model, params
                        if needs_scale:
                            self.reg_scaler = scaler_tmp
                            self.reg_needs_scale = True

                metrics_row.update({f'param_{k}': v for k, v in params.items()})
                results.append(metrics_row)

            except Exception as e:
                self.log(f"Stage2 tune iter {i+1} [{algo}] failed: {e}")

            if progress_cb:
                progress_cb(i + 1, n_iter)

        if best_model is not None:
            self.reg_model = best_model
            self.reg_metrics['r2'] = best_r2
            self.log(f"Stage2 auto-tune [{algo}]: best R2={best_r2:.4f}, params={best_params}")

        df = pd.DataFrame(results).round(4) if results else pd.DataFrame()
        if len(df) > 0:
            df = df.sort_values('R2', ascending=False).reset_index(drop=True)
        return best_params, df

    # ── Generate forecasts ───────────────────────────────────────────────────

    def forecast_future(self, sku_df_featured, horizon_days=30):
        """
        Generate future forecasts using the trained two-stage pipeline.
        Returns aggregate DataFrame: Date, Predicted_Units, Predicted_Sales.
        """
        if self.cls_model is None or self.reg_model is None:
            raise ValueError("Models not trained yet.")

        last_date = sku_df_featured['date'].max()
        future_dates = pd.date_range(
            start=last_date + timedelta(days=1), periods=horizon_days, freq='D'
        )

        # Get unique SKUs (limit to top 200 by historical sales for performance)
        if 'sku_id' in sku_df_featured.columns:
            if 'historical_sales' in sku_df_featured.columns:
                top_skus = (
                    sku_df_featured.groupby('sku_id')['historical_sales']
                    .first().nlargest(200).index.tolist()
                )
            else:
                top_skus = sku_df_featured['sku_id'].unique()[:200].tolist()
        else:
            top_skus = ['ALL']

        # Build future rows using last-known features per SKU
        if 'sku_id' in sku_df_featured.columns and top_skus != ['ALL']:
            last_row_per_sku = (
                sku_df_featured[sku_df_featured['sku_id'].isin(top_skus)]
                .sort_values('date')
                .groupby('sku_id')
                .last()
                .reset_index()
            )
        elif 'sku_id' in sku_df_featured.columns:
            last_row_per_sku = (
                sku_df_featured.sort_values('date')
                .groupby('sku_id')
                .last()
                .reset_index()
            )
        else:
            # No sku_id column — use the last row as a single aggregate record
            last_row_per_sku = sku_df_featured.sort_values('date').tail(1).copy()
            last_row_per_sku.insert(0, 'sku_id', 'ALL')

        # ── Per-SKU historical daily average (used as non-promo baseline) ──────
        # Rolling-7 is often 0 for sparse data, so we use actual average:
        # total units sold ÷ number of calendar days in the dataset.
        n_history_days = max(
            (sku_df_featured['date'].max() - sku_df_featured['date'].min()).days, 1
        )
        if 'sku_id' in sku_df_featured.columns and 'units_sold' in sku_df_featured.columns:
            sku_hist_totals = sku_df_featured.groupby('sku_id')['units_sold'].sum()
            global_daily_per_sku = float(sku_hist_totals.mean() / n_history_days)
            sku_daily_avg = (sku_hist_totals / n_history_days).to_dict()
        else:
            global_daily_per_sku = (
                float(sku_df_featured['units_sold'].sum()) / n_history_days
                if 'units_sold' in sku_df_featured.columns else 1.0
            )
            sku_daily_avg = {}

        # ── Historical promo uplift multiplier ────────────────────────────────
        # Compare average promo-day units vs non-promo-day units to calibrate
        # the Stage 2 regressor output scale.
        if 'is_promotional' in sku_df_featured.columns and 'units_sold' in sku_df_featured.columns:
            promo_df_hist = sku_df_featured[sku_df_featured['is_promotional'] == 1]
            nonpromo_df_hist = sku_df_featured[sku_df_featured['is_promotional'] == 0]
            n_promo_days_hist = max(promo_df_hist['date'].nunique(), 1)
            n_nonpromo_days_hist = max(nonpromo_df_hist['date'].nunique(), 1)
            avg_promo_daily = float(promo_df_hist['units_sold'].sum()) / n_promo_days_hist
            avg_nonpromo_daily = float(nonpromo_df_hist['units_sold'].sum()) / n_nonpromo_days_hist
            promo_uplift_ratio = avg_promo_daily / max(avg_nonpromo_daily, 1e-9)
        else:
            promo_uplift_ratio = 1.3  # default 30% lift during promotions

        future_rows = []
        for future_date in future_dates:
            for _, sku_row in last_row_per_sku.iterrows():
                row = sku_row.to_dict()
                row['date'] = future_date
                row['year'] = future_date.year
                row['month'] = future_date.month
                row['day'] = future_date.day
                row['day_of_week'] = future_date.dayofweek
                row['is_weekend'] = int(future_date.dayofweek >= 5)
                row['quarter'] = future_date.quarter
                row['season'] = future_date.month % 12 // 3 + 1
                # Promotional check
                row['is_promotional'] = self._is_promo_date(future_date)
                row['event_name'] = self._get_event_name(future_date)
                # Zero lags (unknown future)
                row['sales_lag_7'] = 0
                row['sales_lag_30'] = 0
                row['rolling_7'] = sku_row.get('rolling_7', sku_row.get('units_sold', 0))
                row['units_sold'] = 0
                # Historical daily baseline for this SKU (non-promo floor)
                _sku_key = sku_row.get('sku_id', 'ALL')
                row['_daily_baseline'] = float(
                    sku_daily_avg.get(_sku_key, global_daily_per_sku)
                )
                future_rows.append(row)

        if not future_rows:
            return pd.DataFrame({'Date': future_dates, 'Predicted_Sales': [0] * len(future_dates)})

        future_df = pd.DataFrame(future_rows)

        # Encode features
        future_enc = self._encode_features(future_df, self.cat_cols_used, fit=False)
        for col in self.num_cols_used:
            if col in future_enc.columns:
                future_enc[col] = pd.to_numeric(future_enc[col], errors='coerce').fillna(0)

        available_features = [f for f in self.feature_cols if f in future_enc.columns]
        missing_features = [f for f in self.feature_cols if f not in future_enc.columns]
        for f in missing_features:
            future_enc[f] = 0

        X_future = future_enc[self.feature_cols].values.astype(float)

        # Stage 1: Predict promotional flag
        if self.cls_needs_scale:
            X_cls = self.cls_scaler.transform(X_future)
        else:
            X_cls = X_future
        promo_pred = self.cls_model.predict(X_cls)

        # ── Retrieve per-row daily baseline (passed in via future_enc) ──────────
        if '_daily_baseline' in future_enc.columns:
            daily_baseline_arr = future_enc['_daily_baseline'].values.astype(float)
        else:
            daily_baseline_arr = np.full(len(X_future), global_daily_per_sku)

        # Stage 2: Predict quantity for promotional records
        predicted_units = np.zeros(len(X_future))
        promo_mask = promo_pred == 1

        if promo_mask.sum() > 0:
            X_promo = X_future[promo_mask]
            if self.reg_needs_scale:
                X_promo = self.reg_scaler.transform(X_promo)
            qty_raw = np.maximum(self.reg_model.predict(X_promo), 0)
            # Regressor was trained on fractional exploded units_sold values.
            # If the raw output is less than the historical baseline × uplift ratio,
            # fall back to baseline × uplift so promo days always exceed normal days.
            promo_floor = daily_baseline_arr[promo_mask] * max(promo_uplift_ratio, 1.0)
            predicted_units[promo_mask] = np.maximum(qty_raw, promo_floor)

        # For non-promotional days: use historical daily average (correct baseline).
        # rolling_7 is often 0 for sparse/sampled data, so daily_baseline is more reliable.
        if (~promo_mask).sum() > 0:
            predicted_units[~promo_mask] = np.maximum(
                daily_baseline_arr[~promo_mask], 0
            )

        future_df['predicted_units'] = predicted_units
        future_df['is_promo_pred'] = promo_pred.astype(int)

        # Aggregate by date
        agg = future_df.groupby('date').agg(
            Predicted_Units=('predicted_units', 'sum'),
            Promo_SKUs=('is_promo_pred', 'sum'),
        ).reset_index().rename(columns={'date': 'Date'})

        # Estimate dollar sales using avg price
        if 'price_per_unit' in sku_df_featured.columns:
            avg_price = pd.to_numeric(sku_df_featured['price_per_unit'], errors='coerce').mean()
        elif 'Price per Unit' in sku_df_featured.columns:
            avg_price = pd.to_numeric(sku_df_featured['Price per Unit'], errors='coerce').mean()
        else:
            avg_price = 50.0
        avg_price = float(avg_price) if pd.notna(avg_price) and avg_price > 0 else 50.0
        agg['Predicted_Sales'] = agg['Predicted_Units'] * float(avg_price if avg_price > 0 else 50)

        return agg

    def _is_promo_date(self, dt):
        month, day = dt.month, dt.day
        year = dt.year
        promo_periods = [
            (1, 1, 1, 5), (3, 15, 3, 21), (8, 1, 8, 15),
            (11, 25, 11, 28), (12, 20, 12, 26)
        ]
        for sm, sd, em, ed in promo_periods:
            start = datetime(year, sm, sd)
            end = datetime(year, em, ed)
            if start <= dt <= end:
                return 1
        return 0

    def _get_event_name(self, dt):
        events = {
            (1, 1, 1, 5): "New Year",
            (3, 15, 3, 21): "Spring Sale",
            (8, 1, 8, 15): "Back to School",
            (11, 25, 11, 28): "Black Friday",
            (12, 20, 12, 26): "Holiday Sale",
        }
        year = dt.year
        for (sm, sd, em, ed), name in events.items():
            if datetime(year, sm, sd) <= dt <= datetime(year, em, ed):
                return f"{name} {year}"
        return "Regular"

    def get_feature_importance(self, top_n=15, stage='cls'):
        """Feature importance for either stage."""
        model = self.cls_model if stage == 'cls' else self.reg_model
        if model is None:
            return None
        if hasattr(model, 'feature_importances_'):
            return pd.DataFrame({
                'Feature': self.feature_cols,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False).head(top_n)
        elif hasattr(model, 'coef_'):
            coefs = np.abs(model.coef_[0]) if model.coef_.ndim > 1 else np.abs(model.coef_)
            return pd.DataFrame({
                'Feature': self.feature_cols,
                'Importance': coefs
            }).sort_values('Importance', ascending=False).head(top_n)
        return None

    def get_combined_metrics(self):
        """Return merged metrics compatible with model_registry format."""
        return {
            'test_r2': self.reg_metrics.get('r2', 0),
            'test_mae': self.reg_metrics.get('mae', 0),
            'test_rmse': self.reg_metrics.get('rmse', 0),
            'train_r2': self.reg_metrics.get('train_r2', 0),
            'train_mae': self.reg_metrics.get('train_mae', 0),
            'train_rmse': 0,
            'cv_mean': 0,
            'cv_std': 0,
            'cls_f1': self.cls_metrics.get('f1', 0),
            'cls_precision': self.cls_metrics.get('precision', 0),
            'cls_recall': self.cls_metrics.get('recall', 0),
            'cls_accuracy': self.cls_metrics.get('accuracy', 0),
            'cls_auc': self.cls_metrics.get('auc', 0),
            'reg_mape': self.reg_metrics.get('mape', 0),
        }
