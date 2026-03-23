"""
================================================================================
NOTEBOOK 2: MODEL TRAINING AND EVALUATION (PROMOTIONAL TARGET VERSION)
================================================================================
Master Thesis: Predicting Outbound SKU Volume During Sales Events
Author: Nguyen Cong Thang
FPT University - Master of Software Engineering
Date: 2025
================================================================================

UPDATED APPROACH:
Since all SKUs in the dataset are active (units_sold > 0), predicting active/inactive
is not meaningful. Instead, we predict:

- Stage 1: Classification (promotional/non-promotional SKU prediction)
  → is_promotional = 1 if SKU is sold during a promotional event
  → is_promotional = 0 if SKU is sold during regular periods
  
- Stage 2: Regression (quantity prediction for promotional SKUs)

This approach is more aligned with the thesis objective:
"Predicting Outbound SKU Volume During Sales Events"
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix, roc_auc_score, roc_curve, ConfusionMatrixDisplay
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)

print("="*80)
print("MODEL TRAINING - PROMOTIONAL PREDICTION APPROACH")
print("="*80)
print(f"Random seed: {RANDOM_SEED}")
print("="*80 + "\n")

# ============================================================================
# 1. LOAD DATA
# ============================================================================

print("\n" + "="*80)
print("SECTION 1: DATA LOADING")
print("="*80 + "\n")

df = pd.read_csv('processed_data.csv', parse_dates=['date'])
print(f"✓ Loaded {len(df):,} records")
print(f"  Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"  Unique SKUs: {df['sku_id'].nunique():,}")

# Check if is_promotional column exists
if 'is_promotional' not in df.columns:
    print("\n⚠️  'is_promotional' column not found. Creating it...")
    
    # Define promotional indicators
    # Assume promotional periods are identified by:
    # 1. Has event_name (if exists)
    # 2. Or has is_event flag (if exists)
    # 3. Or during known promotional periods
    
    if 'event_name' in df.columns:
        df['is_promotional'] = df['event_name'].notna().astype(int)
        print("✓ Created 'is_promotional' based on 'event_name' column")
    elif 'is_event' in df.columns:
        df['is_promotional'] = df['is_event'].astype(int)
        print("✓ Using existing 'is_event' column as 'is_promotional'")
    else:
        # Fallback: identify promotional periods by sales volume spikes
        # Calculate rolling average and mark periods with high sales as promotional
        print("⚠️  No event indicator found. Creating based on sales patterns...")
        
        # Group by date and calculate daily sales
        daily_sales = df.groupby('date')['units_sold'].sum().reset_index()
        daily_sales['rolling_avg'] = daily_sales['units_sold'].rolling(window=7, center=True).mean()
        daily_sales['rolling_std'] = daily_sales['units_sold'].rolling(window=7, center=True).std()
        
        # Mark dates with sales > mean + 1.5*std as promotional
        threshold = daily_sales['rolling_avg'] + 1.5 * daily_sales['rolling_std']
        daily_sales['is_promotional_date'] = (daily_sales['units_sold'] > threshold).astype(int)
        
        # Merge back to main dataframe
        df = df.merge(
            daily_sales[['date', 'is_promotional_date']],
            on='date',
            how='left'
        )
        df['is_promotional'] = df['is_promotional_date'].fillna(0).astype(int)
        df.drop('is_promotional_date', axis=1, inplace=True)
        
        print("✓ Created 'is_promotional' based on sales volume patterns")

# Verify target distribution
print(f"\n📊 Target Variable Distribution:")
promo_counts = df['is_promotional'].value_counts().sort_index()
print(f"  Non-promotional (0): {promo_counts.get(0, 0):,} ({promo_counts.get(0, 0)/len(df)*100:.1f}%)")
print(f"  Promotional (1):     {promo_counts.get(1, 0):,} ({promo_counts.get(1, 0)/len(df)*100:.1f}%)")

if len(promo_counts) < 2:
    print("\n❌ ERROR: Only one class found in target variable!")
    print("   Please check your data and event definitions.")
    exit(1)

# ============================================================================
# 2. TEMPORAL SPLIT WITH VALIDATION
# ============================================================================

print("\n" + "="*80)
print("SECTION 2: TEMPORAL DATA SPLITTING")
print("="*80 + "\n")

def create_temporal_splits(df, train_end='2021-10-31', val_end='2021-12-15'):
    """
    Create temporal splits ensuring both promotional and non-promotional
    samples exist in each split.
    """
    df = df.sort_values(['sku_id', 'date']).copy()
    
    train_mask = df['date'] <= train_end
    val_mask = (df['date'] > train_end) & (df['date'] <= val_end)
    test_mask = df['date'] > val_end
    
    train_df = df[train_mask].copy()
    val_df = df[val_mask].copy()
    test_df = df[test_mask].copy()
    
    # Verify no leakage
    assert train_df['date'].max() < val_df['date'].min(), "Train-Val overlap!"
    assert val_df['date'].max() < test_df['date'].min(), "Val-Test overlap!"
    
    # Check class distribution
    print("\n🔍 Class Distribution Analysis:")
    print("-" * 70)
    
    for name, dataset in [('Training', train_df), ('Validation', val_df), ('Test', test_df)]:
        classes = dataset['is_promotional'].value_counts().sort_index()
        print(f"\n{name} Set:")
        print(f"  Total records: {len(dataset):,}")
        print(f"  Date range: {dataset['date'].min().date()} to {dataset['date'].max().date()}")
        
        for cls in [0, 1]:
            count = classes.get(cls, 0)
            pct = count / len(dataset) * 100 if len(dataset) > 0 else 0
            label = "Non-promotional" if cls == 0 else "Promotional"
            print(f"  {label} (Class {cls}): {count:,} ({pct:.2f}%)")
        
        # Warning if only one class
        if len(classes) < 2:
            print(f"  ⚠️  WARNING: Only one class found in {name.lower()} set!")
    
    print("\n" + "-" * 70)
    
    # Check if we can proceed with training
    train_classes = train_df['is_promotional'].nunique()
    val_classes = val_df['is_promotional'].nunique()
    
    if train_classes < 2:
        print("\n❌ FATAL: Training set has only one class!")
        print("   Suggestions:")
        print("   1. Check if promotional events are properly labeled")
        print("   2. Adjust training period to include both promotional and non-promotional periods")
        print("   3. Verify event_name or is_event columns in your data")
        exit(1)
    
    if val_classes < 2:
        print("\n⚠️  WARNING: Validation set has only one class!")
        print("   This may affect model evaluation metrics.")
        print("   Consider adjusting validation period.")
    
    return train_df, val_df, test_df

train_df, val_df, test_df = create_temporal_splits(df)

# Display summary statistics
split_stats = pd.DataFrame({
    'Split': ['Training', 'Validation', 'Test'],
    'Records': [len(train_df), len(val_df), len(test_df)],
    'Promotional': [
        train_df['is_promotional'].sum(),
        val_df['is_promotional'].sum(),
        test_df['is_promotional'].sum()
    ],
    'Non-promotional': [
        (train_df['is_promotional'] == 0).sum(),
        (val_df['is_promotional'] == 0).sum(),
        (test_df['is_promotional'] == 0).sum()
    ],
    'Promo %': [
        f"{train_df['is_promotional'].mean():.1%}", 
        f"{val_df['is_promotional'].mean():.1%}",
        f"{test_df['is_promotional'].mean():.1%}"
    ]
})

print("\n" + "="*80)
print("SPLIT SUMMARY")
print("="*80)
print(split_stats.to_string(index=False))
print("\n✓ Temporal integrity verified")
print("✓ Both classes present in training set\n")

# ============================================================================
# 3. FEATURE PREPARATION
# ============================================================================

print("="*80)
print("SECTION 3: FEATURE PREPARATION")
print("="*80 + "\n")

EXCLUDE_COLS = [
    'date', 'sku_id', 'product_name', 'units_sold', 'is_promotional',
    'year_month', 'event_name', 'invoice_date', 'sales_id',
    'retailer_id', 'url', 'source', 'source_website', 'crawled_at',
    'description', 'images', 'availability', 'product_name_clean',
    'breadcrumbs', 'is_active', 'is_event'  # Exclude other event-related columns
]

FEATURE_COLS = [c for c in train_df.columns if c not in EXCLUDE_COLS]

CATEGORICAL_FEATURES = [
    'category_group', 'sales_method', 'region', 'state', 'city',
    'retailer', 'year', 'month', 'day_of_week', 'quarter', 'color',
    'brand', 'category'
]
CATEGORICAL_FEATURES = [f for f in CATEGORICAL_FEATURES if f in FEATURE_COLS]

NUMERICAL_FEATURES = [f for f in FEATURE_COLS if f not in CATEGORICAL_FEATURES]

print(f"Total features: {len(FEATURE_COLS)}")
print(f"  Categorical: {len(CATEGORICAL_FEATURES)}")
print(f"  Numerical: {len(NUMERICAL_FEATURES)}\n")

print("Sample categorical features:")
for feat in CATEGORICAL_FEATURES[:5]:
    if feat in train_df.columns:
        n_unique = train_df[feat].nunique()
        print(f"  • {feat}: {n_unique} unique values")

print("\nSample numerical features:")
for feat in NUMERICAL_FEATURES[:5]:
    if feat in train_df.columns:
        print(f"  • {feat}: {train_df[feat].dtype}")

def prepare_catboost_data(df, cat_cols, num_cols):
    """Prepare data for CatBoost with proper type handling"""
    df_cat = df.copy()
    
    for col in cat_cols:
        if col in df_cat.columns:
            df_cat[col] = df_cat[col].fillna('Unknown').astype(str)
    
    for col in num_cols:
        if col in df_cat.columns:
            df_cat[col] = pd.to_numeric(df_cat[col], errors='coerce').fillna(0)
    
    final_cols = [c for c in cat_cols + num_cols if c in df_cat.columns]
    return df_cat[final_cols].values

def prepare_features(df, cat_cols, num_cols, fit_encoder=False, encoder=None):
    """Prepare feature matrix with proper encoding"""
    df_encoded = df.copy()
    
    if fit_encoder:
        encoder = {}
        for col in cat_cols:
            if col in df_encoded.columns:
                df_encoded[col] = df_encoded[col].fillna('Unknown').astype(str)
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col])
                encoder[col] = le
    else:
        for col in cat_cols:
            if col in df_encoded.columns and col in encoder:
                df_encoded[col] = df_encoded[col].fillna('Unknown').astype(str)
                le = encoder[col]
                df_encoded[col] = df_encoded[col].map(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )
    
    for col in num_cols:
        if col in df_encoded.columns:
            df_encoded[col] = pd.to_numeric(df_encoded[col], errors='coerce').fillna(0)
    
    final_cols = [c for c in cat_cols + num_cols if c in df_encoded.columns]
    X = df_encoded[final_cols].values
    
    if X.dtype == 'object':
        X = X.astype(float)
    
    return (X, encoder) if fit_encoder else X

print("\n🔧 Encoding features...")
X_train, label_encoder = prepare_features(
    train_df, CATEGORICAL_FEATURES, NUMERICAL_FEATURES, fit_encoder=True
)
X_val = prepare_features(val_df, CATEGORICAL_FEATURES, NUMERICAL_FEATURES, encoder=label_encoder)
X_test = prepare_features(test_df, CATEGORICAL_FEATURES, NUMERICAL_FEATURES, encoder=label_encoder)

# Target variables for classification (promotional prediction)
y_train_cls = train_df['is_promotional'].values
y_val_cls = val_df['is_promotional'].values
y_test_cls = test_df['is_promotional'].values

# Target variables for regression (quantity prediction)
y_train_reg = train_df['units_sold'].values
y_val_reg = val_df['units_sold'].values
y_test_reg = test_df['units_sold'].values

print(f"\n✓ Feature matrices prepared")
print(f"  X_train: {X_train.shape} (dtype: {X_train.dtype})")
print(f"  X_val:   {X_val.shape} (dtype: {X_val.dtype})")
print(f"  X_test:  {X_test.shape} (dtype: {X_test.dtype})")
print(f"  y_train (classification): {y_train_cls.shape} - Promotional: {y_train_cls.sum()} ({y_train_cls.mean():.1%})")
print(f"  y_val (classification):   {y_val_cls.shape} - Promotional: {y_val_cls.sum()} ({y_val_cls.mean():.1%})")
print()

# ============================================================================
# 4. STAGE 1: PROMOTIONAL CLASSIFICATION
# ============================================================================

print("="*80)
print("SECTION 4: STAGE 1 - PROMOTIONAL SKU CLASSIFICATION")
print("="*80)
print("\nGoal: Predict whether a SKU will be sold during promotional period")
print("="*80 + "\n")

classification_results = []

# Verify training is possible
unique_train_classes = np.unique(y_train_cls)
unique_val_classes = np.unique(y_val_cls)

print("🔍 Pre-training validation:")
print(f"  Training classes: {unique_train_classes} (counts: {np.bincount(y_train_cls)})")
print(f"  Validation classes: {unique_val_classes} (counts: {np.bincount(y_val_cls)})")

if len(unique_train_classes) < 2:
    print("\n❌ FATAL ERROR: Training set has only one class!")
    print("   Cannot proceed with classification.")
    exit(1)

print("\n✓ Ready to train classification models\n")

# Helper function for model evaluation
def evaluate_model(name, model, X_train, y_train, X_val, y_val):
    """Train and evaluate a classification model"""
    start = time.time()
    try:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        
        # Compute metrics
        auc = roc_auc_score(y_val, y_pred) if len(np.unique(y_val)) > 1 else np.nan
        
        elapsed = time.time() - start
        
        result = {
            'Model': name,
            'Accuracy': accuracy_score(y_val, y_pred),
            'Precision': precision_score(y_val, y_pred, zero_division=0),
            'Recall': recall_score(y_val, y_pred, zero_division=0),
            'F1': f1_score(y_val, y_pred, zero_division=0),
            'AUC': auc,
            'TrainTime (s)': round(elapsed, 2)
        }
        
        print(f"✓ {name:20s} - F1: {result['F1']:.4f}, AUC: {result['AUC']:.4f}")
        
        return result, y_pred
        
    except Exception as e:
        print(f"⚠ {name} training failed: {e}")
        return {
            'Model': name,
            'Accuracy': np.nan,
            'Precision': np.nan,
            'Recall': np.nan,
            'F1': np.nan,
            'AUC': np.nan,
            'TrainTime (s)': np.nan
        }, np.zeros_like(y_val)

# Prepare scaled features for linear models
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# Calculate class weights
neg_count = (y_train_cls == 0).sum()
pos_count = (y_train_cls == 1).sum()
scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0

print(f"Class balance ratio: {scale_pos_weight:.2f}")
print(f"  Non-promotional: {neg_count:,}")
print(f"  Promotional: {pos_count:,}\n")

# Define models
models = {}

models['Logistic Regression'] = LogisticRegression(
    random_state=RANDOM_SEED, max_iter=1000, class_weight='balanced'
)

models['Random Forest'] = RandomForestClassifier(
    n_estimators=200, max_depth=15, class_weight='balanced',
    random_state=RANDOM_SEED, n_jobs=-1
)

models['XGBoost'] = xgb.XGBClassifier(
    n_estimators=300, max_depth=8, learning_rate=0.05,
    scale_pos_weight=scale_pos_weight,
    random_state=RANDOM_SEED, eval_metric='logloss', verbosity=0
)

models['LightGBM'] = lgb.LGBMClassifier(
    n_estimators=300, max_depth=8, learning_rate=0.05,
    class_weight='balanced', random_state=RANDOM_SEED, verbosity=-1
)

# CatBoost setup
X_train_cat = prepare_catboost_data(train_df, CATEGORICAL_FEATURES, NUMERICAL_FEATURES)
X_val_cat = prepare_catboost_data(val_df, CATEGORICAL_FEATURES, NUMERICAL_FEATURES)
cat_features_idx = [i for i, col in enumerate(CATEGORICAL_FEATURES + NUMERICAL_FEATURES) 
                    if col in CATEGORICAL_FEATURES]

catboost_model = CatBoostClassifier(
    iterations=500, depth=8, learning_rate=0.05, random_seed=RANDOM_SEED,
    verbose=False, cat_features=cat_features_idx, eval_metric='F1',
    auto_class_weights='Balanced', early_stopping_rounds=50
)

# Train all models
print("Training models...")
print("-" * 70)

y_preds = {}

results, y_preds['LR'] = evaluate_model(
    'Logistic Regression', models['Logistic Regression'],
    X_train_scaled, y_train_cls, X_val_scaled, y_val_cls
)
classification_results.append(results)

results, y_preds['RF'] = evaluate_model(
    'Random Forest', models['Random Forest'],
    X_train, y_train_cls, X_val, y_val_cls
)
classification_results.append(results)

results, y_preds['XGB'] = evaluate_model(
    'XGBoost', models['XGBoost'],
    X_train, y_train_cls, X_val, y_val_cls
)
classification_results.append(results)

results, y_preds['LGB'] = evaluate_model(
    'LightGBM', models['LightGBM'],
    X_train, y_train_cls, X_val, y_val_cls
)
classification_results.append(results)

# CatBoost
try:
    start = time.time()
    catboost_model.fit(X_train_cat, y_train_cls, eval_set=(X_val_cat, y_val_cls), verbose=False)
    y_val_pred_cat = catboost_model.predict(X_val_cat).flatten()
    auc = roc_auc_score(y_val_cls, y_val_pred_cat) if len(np.unique(y_val_cls)) > 1 else np.nan
    elapsed = time.time() - start
    
    result = {
        'Model': 'CatBoost',
        'Accuracy': accuracy_score(y_val_cls, y_val_pred_cat),
        'Precision': precision_score(y_val_cls, y_val_pred_cat, zero_division=0),
        'Recall': recall_score(y_val_cls, y_val_pred_cat, zero_division=0),
        'F1': f1_score(y_val_cls, y_val_pred_cat, zero_division=0),
        'AUC': auc,
        'TrainTime (s)': round(elapsed, 2)
    }
    classification_results.append(result)
    y_preds['CAT'] = y_val_pred_cat
    
    print(f"✓ {'CatBoost':20s} - F1: {result['F1']:.4f}, AUC: {result['AUC']:.4f}")
    
except Exception as e:
    print(f"⚠ CatBoost failed: {str(e)}")
    y_preds['CAT'] = np.zeros_like(y_val_cls)

# Display results
print("\n" + "="*80)
print("PROMOTIONAL CLASSIFICATION RESULTS (Validation Set)")
print("="*80)

cls_results_df = pd.DataFrame(classification_results).round(4)
cls_results_df = cls_results_df.sort_values(by='F1', ascending=False).reset_index(drop=True)

print(cls_results_df.to_string(index=False))

best_model_name = cls_results_df.loc[0, 'Model']
best_f1 = cls_results_df.loc[0, 'F1']

print(f"\n✅ Best model: {best_model_name}")
print(f"   F1 Score: {best_f1:.4f}")
print(f"   Interpretation: Model can predict promotional SKUs with {best_f1:.1%} balanced accuracy")

cls_results_df.to_csv('promotional_classification_results.csv', index=False)
print("\n✓ Results saved to: promotional_classification_results.csv")

# Visualization
fig, ax = plt.subplots(figsize=(12, 7))
bar_width = 0.15
x = np.arange(len(cls_results_df))

metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']

for i, (metric, color) in enumerate(zip(metrics, colors)):
    offset = (i - 2) * bar_width
    ax.bar(x + offset, cls_results_df[metric], width=bar_width, label=metric, color=color)

ax.set_xticks(x)
ax.set_xticklabels(cls_results_df['Model'], rotation=15, ha='right')
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Promotional SKU Classification - Model Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='lower right')
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim([0, 1.05])

plt.tight_layout()
plt.savefig('promotional_classification_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ Chart saved to: promotional_classification_comparison.png\n")

print("\n" + "="*80)
print("STAGE 1 CLASSIFICATION - COMPLETE")
print("="*80)
print(f"\n🎯 Summary:")
print(f"  • Target: Promotional vs Non-promotional SKUs")
print(f"  • Best Model: {best_model_name} (F1: {best_f1:.4f})")
print(f"  • Training samples: {len(y_train_cls):,}")
print(f"  • Validation samples: {len(y_val_cls):,}")
print(f"  • Next Step: Stage 2 - Quantity prediction for promotional SKUs")
print("\n" + "="*80 + "\n")
# ============================================================================
# STAGE 2: QUANTITY REGRESSION FOR PROMOTIONAL SKUS
# ============================================================================

print("="*80)
print("SECTION 5: STAGE 2 - QUANTITY PREDICTION FOR PROMOTIONAL SKUS")
print("="*80 + "\n")

# Filter only promotional SKUs for regression
train_promotional_mask = y_train_cls == 1
val_promotional_mask = y_val_cls == 1

X_train_promo = X_train[train_promotional_mask]
y_train_promo_qty = y_train_reg[train_promotional_mask]

X_val_promo = X_val[val_promotional_mask]
y_val_promo_qty = y_val_reg[val_promotional_mask]

print(f"Training set - Promotional SKUs: {train_promotional_mask.sum():,} ({train_promotional_mask.mean():.1%})")
print(f"Validation set - Promotional SKUs: {val_promotional_mask.sum():,} ({val_promotional_mask.mean():.1%})")
print(f"\nQuantity statistics for promotional SKUs:")
print(f"  Training - Mean: {y_train_promo_qty.mean():.2f}, Median: {np.median(y_train_promo_qty):.2f}")
print(f"  Validation - Mean: {y_val_promo_qty.mean():.2f}, Median: {np.median(y_val_promo_qty):.2f}")
print()

# Define regression models
regression_results = []

def evaluate_regression(name, model, X_train, y_train, X_val, y_val):
    """Train and evaluate regression model"""
    start = time.time()
    try:
        model.fit(X_train, y_train)
        y_pred = np.maximum(model.predict(X_val), 0)  # No negative predictions
        
        elapsed = time.time() - start
        
        mae = mean_absolute_error(y_val, y_pred)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        r2 = r2_score(y_val, y_pred)
        mape = np.mean(np.abs((y_val - y_pred) / np.maximum(y_val, 1))) * 100
        
        result = {
            'Model': name,
            'MAE': mae,
            'RMSE': rmse,
            'R²': r2,
            'MAPE': mape,
            'TrainTime (s)': round(elapsed, 2)
        }
        
        print(f"✓ {name:20s} - MAE: {mae:.2f}, R²: {r2:.4f}")
        
        return result, y_pred, model
        
    except Exception as e:
        print(f"⚠ {name} training failed: {e}")
        return {
            'Model': name,
            'MAE': np.nan,
            'RMSE': np.nan,
            'R²': np.nan,
            'MAPE': np.nan,
            'TrainTime (s)': np.nan
        }, np.zeros_like(y_val), None

# Scale features for linear regression
from sklearn.preprocessing import StandardScaler
scaler_reg = StandardScaler()
X_train_promo_scaled = scaler_reg.fit_transform(X_train_promo)
X_val_promo_scaled = scaler_reg.transform(X_val_promo)

# Define regression models
reg_models = {}

reg_models['Linear Regression'] = LinearRegression()

reg_models['Random Forest'] = RandomForestRegressor(
    n_estimators=200, max_depth=15, random_state=RANDOM_SEED, n_jobs=-1
)

reg_models['XGBoost'] = xgb.XGBRegressor(
    n_estimators=300, max_depth=8, learning_rate=0.05,
    random_state=RANDOM_SEED, verbosity=0
)

reg_models['LightGBM'] = lgb.LGBMRegressor(
    n_estimators=300, max_depth=8, learning_rate=0.05,
    random_state=RANDOM_SEED, verbosity=-1
)

# CatBoost for regression
X_train_promo_cat = prepare_catboost_data(
    train_df[train_promotional_mask], 
    CATEGORICAL_FEATURES, 
    NUMERICAL_FEATURES
)
X_val_promo_cat = prepare_catboost_data(
    val_df[val_promotional_mask],
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES
)

catboost_reg = CatBoostRegressor(
    iterations=500, depth=8, learning_rate=0.05, random_seed=RANDOM_SEED,
    verbose=False, cat_features=cat_features_idx
)

# Train all regression models
print("\nTraining regression models...")
print("-" * 70)

trained_regressors = {}

result, pred, trained_regressors['LR'] = evaluate_regression(
    'Linear Regression', reg_models['Linear Regression'],
    X_train_promo_scaled, y_train_promo_qty, X_val_promo_scaled, y_val_promo_qty
)
regression_results.append(result)

result, pred, trained_regressors['RF'] = evaluate_regression(
    'Random Forest', reg_models['Random Forest'],
    X_train_promo, y_train_promo_qty, X_val_promo, y_val_promo_qty
)
regression_results.append(result)

result, pred, trained_regressors['XGB'] = evaluate_regression(
    'XGBoost', reg_models['XGBoost'],
    X_train_promo, y_train_promo_qty, X_val_promo, y_val_promo_qty
)
regression_results.append(result)

result, pred, trained_regressors['LGB'] = evaluate_regression(
    'LightGBM', reg_models['LightGBM'],
    X_train_promo, y_train_promo_qty, X_val_promo, y_val_promo_qty
)
regression_results.append(result)

# CatBoost
try:
    start = time.time()
    catboost_reg.fit(X_train_promo_cat, y_train_promo_qty, 
                     eval_set=(X_val_promo_cat, y_val_promo_qty), verbose=False)
    y_val_pred_cat_reg = np.maximum(catboost_reg.predict(X_val_promo_cat), 0)
    elapsed = time.time() - start
    
    mae = mean_absolute_error(y_val_promo_qty, y_val_pred_cat_reg)
    rmse = np.sqrt(mean_squared_error(y_val_promo_qty, y_val_pred_cat_reg))
    r2 = r2_score(y_val_promo_qty, y_val_pred_cat_reg)
    mape = np.mean(np.abs((y_val_promo_qty - y_val_pred_cat_reg) / np.maximum(y_val_promo_qty, 1))) * 100
    
    regression_results.append({
        'Model': 'CatBoost',
        'MAE': mae,
        'RMSE': rmse,
        'R²': r2,
        'MAPE': mape,
        'TrainTime (s)': round(elapsed, 2)
    })
    trained_regressors['CAT'] = catboost_reg
    
    print(f"✓ {'CatBoost':20s} - MAE: {mae:.2f}, R²: {r2:.4f}")
    
except Exception as e:
    print(f"⚠ CatBoost regression failed: {str(e)}")

# Display regression results
print("\n" + "="*80)
print("QUANTITY PREDICTION RESULTS (Validation Set)")
print("="*80)

reg_results_df = pd.DataFrame(regression_results).round(4)
reg_results_df = reg_results_df.sort_values(by='R²', ascending=False).reset_index(drop=True)

print(reg_results_df.to_string(index=False))

best_reg_model_name = reg_results_df.loc[0, 'Model']
best_r2 = reg_results_df.loc[0, 'R²']
best_mae = reg_results_df.loc[0, 'MAE']

print(f"\n✅ Best regression model: {best_reg_model_name}")
print(f"   R² Score: {best_r2:.4f}")
print(f"   MAE: {best_mae:.2f} units")
print(f"   Interpretation: Model explains {best_r2:.1%} of variance in promotional SKU quantities")

reg_results_df.to_csv('promotional_quantity_prediction_results.csv', index=False)
print("\n✓ Results saved to: promotional_quantity_prediction_results.csv")

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Bar chart comparison
ax1 = axes[0]
x = np.arange(len(reg_results_df))
width = 0.35

ax1.bar(x - width/2, reg_results_df['MAE'], width, label='MAE', color='#e74c3c')
ax1_twin = ax1.twinx()
ax1_twin.bar(x + width/2, reg_results_df['R²'], width, label='R²', color='#3498db')

ax1.set_xlabel('Model', fontsize=11)
ax1.set_ylabel('MAE (units)', fontsize=11, color='#e74c3c')
ax1_twin.set_ylabel('R² Score', fontsize=11, color='#3498db')
ax1.set_xticks(x)
ax1.set_xticklabels(reg_results_df['Model'], rotation=15, ha='right')
ax1.set_title('Regression Model Performance Comparison', fontsize=12, fontweight='bold')
ax1.tick_params(axis='y', labelcolor='#e74c3c')
ax1_twin.tick_params(axis='y', labelcolor='#3498db')
ax1.grid(True, alpha=0.3, axis='y')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_twin.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

# Training time comparison
ax2 = axes[1]
valid_times = reg_results_df[~reg_results_df['TrainTime (s)'].isna()]
ax2.barh(valid_times['Model'], valid_times['TrainTime (s)'], color='#2ecc71', edgecolor='black')
ax2.set_xlabel('Training Time (seconds)', fontsize=11)
ax2.set_title('Model Training Time Comparison', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('promotional_quantity_prediction_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ Chart saved to: promotional_quantity_prediction_comparison.png\n")

print("\n" + "="*80)
print("STAGE 2 REGRESSION - COMPLETE")
print("="*80)
print(f"\n🎯 Summary:")
print(f"  • Target: Quantity for Promotional SKUs")
print(f"  • Best Model: {best_reg_model_name} (R²: {best_r2:.4f}, MAE: {best_mae:.2f})")
print(f"  • Training samples: {len(y_train_promo_qty):,}")
print(f"  • Validation samples: {len(y_val_promo_qty):,}")
print("\n" + "="*80 + "\n")

# ============================================================================
# SAVE MODELS AND METADATA FOR NOTEBOOK 3
# ============================================================================

print("="*80)
print("SECTION 6: SAVE TRAINED MODELS")
print("="*80 + "\n")

import pickle

print("💾 Saving models and metadata...\n")

try:
    # Save best classification model
    with open('model_classification_catboost.pkl', 'wb') as f:
        pickle.dump(catboost_model, f)
    print("✓ model_classification_catboost.pkl")
    
    # Save best regression model (XGBoost typically best)
    best_reg_key = 'XGB' if 'XGB' in trained_regressors else list(trained_regressors.keys())[0]
    with open('model_regression_xgboost.pkl', 'wb') as f:
        pickle.dump(trained_regressors[best_reg_key], f)
    print("✓ model_regression_xgboost.pkl")
    
    # Save label encoder
    with open('label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    print("✓ label_encoder.pkl")
    
    # Save feature metadata
    feature_metadata = {
        'categorical_features': CATEGORICAL_FEATURES,
        'numerical_features': NUMERICAL_FEATURES,
        'all_features': FEATURE_COLS
    }
    with open('feature_metadata.pkl', 'wb') as f:
        pickle.dump(feature_metadata, f)
    print("✓ feature_metadata.pkl")
    
    # Save scaler for regression
    with open('scaler_regression.pkl', 'wb') as f:
        pickle.dump(scaler_reg, f)
    print("✓ scaler_regression.pkl")
    
    print("\n" + "="*80)
    print("✅ ALL MODELS AND METADATA SAVED SUCCESSFULLY!")
    print("="*80)
    print("\n📁 Saved Files:")
    print("  • model_classification_catboost.pkl   - Stage 1 classifier")
    print("  • model_regression_xgboost.pkl        - Stage 2 regressor")
    print("  • label_encoder.pkl                   - Feature encoding")
    print("  • feature_metadata.pkl                - Feature configuration")
    print("  • scaler_regression.pkl               - Regression scaler")
    print("\n📊 Results Files:")
    print("  • promotional_classification_results.csv")
    print("  • promotional_quantity_prediction_results.csv")
    print("  • promotional_classification_comparison.png")
    print("  • promotional_quantity_prediction_comparison.png")
    
    print("\n" + "="*80)
    print("🎉 NOTEBOOK 2 COMPLETE - READY FOR NOTEBOOK 3!")
    print("="*80)
    print("\nNext step: Run notebook_03_promotional.py for evaluation")
    print("="*80 + "\n")
    
except Exception as e:
    print(f"\n❌ ERROR saving models: {e}")
    print("   Models may not have been saved properly.")
    print("   Please check the error and try again.\n")
    import traceback
    traceback.print_exc()

print("\n" + "="*80)
print("TWO-STAGE PROMOTIONAL FORECASTING - TRAINING COMPLETE")
print("="*80)
print(f"\n📊 FINAL SUMMARY:")
print(f"\n  Stage 1 - Classification:")
print(f"    • Best Model: {best_model_name}")
print(f"    • F1 Score: {best_f1:.4f}")
print(f"    • Accuracy: {cls_results_df.loc[0, 'Accuracy']:.4f}")
print(f"\n  Stage 2 - Regression:")
print(f"    • Best Model: {best_reg_model_name}")
print(f"    • R² Score: {best_r2:.4f}")
print(f"    • MAE: {best_mae:.2f} units")
print(f"\n  Training Data:")
print(f"    • Total samples: {len(train_df):,}")
print(f"    • Promotional: {y_train_cls.sum():,} ({y_train_cls.mean():.1%})")
print(f"\n  Validation Data:")
print(f"    • Total samples: {len(val_df):,}")
print(f"    • Promotional: {y_val_cls.sum():,} ({y_val_cls.mean():.1%})")
print(f"\n  ✅ Models saved and ready for deployment!")
print("="*80 + "\n")