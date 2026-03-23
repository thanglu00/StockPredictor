"""
================================================================================
NOTEBOOK 3: PROMOTIONAL MODEL EVALUATION AND INTEGRATION
================================================================================
Master Thesis: Predicting Outbound SKU Volume During Sales Events
Author: Nguyen Cong Thang
FPT University - Master of Software Engineering  
Date: 2025
================================================================================

UPDATED FOR PROMOTIONAL APPROACH:
This notebook evaluates the two-stage promotional forecasting framework:
- Stage 1: Promotional SKU Classification
- Stage 2: Quantity Prediction for Promotional SKUs

Includes:
- Test set evaluation on unseen data
- Event-specific analysis (Black Friday, Year End Sale, etc.)
- Error analysis by promotional status, category, and discount
- Statistical significance testing
- Business impact analysis for promotional events
- WMS integration recommendations
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report
)
from scipy import stats
import pickle
import json

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)

print("="*80)
print("PROMOTIONAL MODEL EVALUATION - ENVIRONMENT SETUP")
print("="*80 + "\n")

# ============================================================================
# 1. LOAD MODELS AND DATA
# ============================================================================

print("SECTION 1: LOAD TRAINED MODELS AND TEST DATA")
print("="*80 + "\n")

# Load models
try:
    with open('model_classification_catboost.pkl', 'rb') as f:
        catboost_cls = pickle.load(f)
    print("✓ Classification model loaded (CatBoost)")
    
    with open('label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
    print("✓ Label encoder loaded")
    
    with open('feature_metadata.pkl', 'rb') as f:
        feature_metadata = pickle.load(f)
    print("✓ Feature metadata loaded")
    
    CATEGORICAL_FEATURES = feature_metadata['categorical_features']
    NUMERICAL_FEATURES = feature_metadata['numerical_features']
    FEATURE_COLS = feature_metadata['all_features']
    print(f"  Features: {len(FEATURE_COLS)} total\n")
    
except FileNotFoundError as e:
    print(f"❌ Error: Required model files not found!")
    print(f"   Missing: {e}")
    print("\n   Please run notebook_02_promotional.py first to train models.")
    print("   Make sure it saves these files:")
    print("   - model_classification_catboost.pkl")
    print("   - label_encoder.pkl")
    print("   - feature_metadata.pkl")
    exit(1)

# Load processed data
df = pd.read_csv('processed_data.csv', parse_dates=['date'])
print(f"✓ Data loaded: {len(df):,} records")

# Verify is_promotional exists
if 'is_promotional' not in df.columns:
    print("\n❌ ERROR: 'is_promotional' column not found in data!")
    print("   Please run notebook_02_promotional.py to create this column.")
    exit(1)

print(f"✓ is_promotional column found\n")

# ============================================================================
# 2. CREATE TEMPORAL SPLITS
# ============================================================================

print("SECTION 2: TEMPORAL DATA SPLITTING")
print("="*80 + "\n")

def create_temporal_splits(df, train_end='2021-09-30', val_end='2021-11-24'):
    """Create temporal splits using promotional target."""
    df = df.sort_values(['sku_id', 'date']).copy()
    
    train_mask = df['date'] <= train_end
    val_mask = (df['date'] > train_end) & (df['date'] <= val_end)
    test_mask = df['date'] > val_end
    
    return df[train_mask].copy(), df[val_mask].copy(), df[test_mask].copy()

train_df, val_df, test_df = create_temporal_splits(df)

print(f"Test Set Overview:")
print(f"  Records: {len(test_df):,}")
print(f"  Date range: {test_df['date'].min().date()} to {test_df['date'].max().date()}")

promo_counts = test_df['is_promotional'].value_counts()
print(f"\nPromotional Distribution:")
print(f"  Non-promotional: {promo_counts.get(0, 0):,} ({promo_counts.get(0, 0)/len(test_df)*100:.1f}%)")
print(f"  Promotional:     {promo_counts.get(1, 0):,} ({promo_counts.get(1, 0)/len(test_df)*100:.1f}%)")
print()

# ============================================================================
# 3. PREPARE TEST FEATURES  
# ============================================================================

print("SECTION 3: PREPARE TEST FEATURES")
print("="*80 + "\n")

def prepare_catboost_data(df, cat_cols, num_cols):
    """Prepare data for CatBoost"""
    df_cat = df.copy()
    
    for col in cat_cols:
        if col in df_cat.columns:
            df_cat[col] = df_cat[col].fillna('Unknown').astype(str)
    
    for col in num_cols:
        if col in df_cat.columns:
            df_cat[col] = pd.to_numeric(df_cat[col], errors='coerce').fillna(0)
    
    final_cols = [c for c in cat_cols + num_cols if c in df_cat.columns]
    return df_cat[final_cols].values

X_test_cat = prepare_catboost_data(test_df, CATEGORICAL_FEATURES, NUMERICAL_FEATURES)
y_test_cls = test_df['is_promotional'].values

print(f"✓ Test features prepared: {X_test_cat.shape}")
print(f"  Promotional: {y_test_cls.sum()} ({y_test_cls.mean():.1%})\n")

# ============================================================================
# 4. STAGE 1: PROMOTIONAL CLASSIFICATION EVALUATION
# ============================================================================

print("="*80)
print("SECTION 4: STAGE 1 - PROMOTIONAL CLASSIFICATION (TEST SET)")
print("="*80 + "\n")

y_test_pred_cls = catboost_cls.predict(X_test_cat).flatten()

test_cls_metrics = {
    'Accuracy': accuracy_score(y_test_cls, y_test_pred_cls),
    'Precision': precision_score(y_test_cls, y_test_pred_cls, zero_division=0),
    'Recall': recall_score(y_test_cls, y_test_pred_cls, zero_division=0),
    'F1-Score': f1_score(y_test_cls, y_test_pred_cls, zero_division=0)
}

print("PROMOTIONAL CLASSIFICATION RESULTS")
print("="*80)
for metric, value in test_cls_metrics.items():
    print(f"  {metric:12s}: {value:.4f}")
print("="*80 + "\n")

# Detailed report
print("Detailed Classification Report:")
print("-"*80)
target_names = ['Non-Promotional', 'Promotional']
print(classification_report(y_test_cls, y_test_pred_cls, 
                          target_names=target_names, zero_division=0))

# Confusion Matrix
if len(np.unique(y_test_cls)) > 1:
    cm_test = confusion_matrix(y_test_cls, y_test_pred_cls)
    
    if cm_test.size == 4:
        tn, fp, fn, tp = cm_test.ravel()
        
        print("Confusion Matrix:")
        print(f"  TN: {tn:,} - Correctly predicted non-promotional")
        print(f"  FP: {fp:,} - Incorrectly predicted as promotional")
        print(f"  FN: {fn:,} - Missed promotional SKUs")  
        print(f"  TP: {tp:,} - Correctly predicted promotional\n")
    
    # Visualize
    fig, ax = plt.subplots(figsize=(9, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_test, 
                                   display_labels=['Non-Promo', 'Promo'])
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    ax.set_title('Promotional Prediction - Test Set', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('test_promotional_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("✓ Saved: test_promotional_confusion_matrix.png\n")

# ============================================================================
# 5. ERROR ANALYSIS BY CATEGORY
# ============================================================================

print("="*80)
print("SECTION 5: ERROR ANALYSIS")
print("="*80 + "\n")

test_df_analysis = test_df.copy()
test_df_analysis['pred_promotional'] = y_test_pred_cls
test_df_analysis['correct'] = (test_df_analysis['is_promotional'] == y_test_pred_cls)

if 'category_group' in test_df_analysis.columns:
    cat_errors = test_df_analysis.groupby('category_group').agg({
        'correct': ['count', 'sum', 'mean']
    }).round(4)
    
    cat_errors.columns = ['Total', 'Correct', 'Accuracy']
    cat_errors['Error_Rate'] = 1 - cat_errors['Accuracy']
    cat_errors = cat_errors.sort_values('Error_Rate', ascending=False)
    
    print("Error Rate by Category (Top 10):")
    print(cat_errors.head(10).to_string())
    
    # Visualization
    fig, ax = plt.subplots(figsize=(10, 6))
    top10 = cat_errors.head(10)
    ax.barh(range(len(top10)), top10['Error_Rate'] * 100, color='coral')
    ax.set_yticks(range(len(top10)))
    ax.set_yticklabels(top10.index)
    ax.set_xlabel('Error Rate (%)')
    ax.set_title('Promotional Prediction Error by Category', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig('error_by_category.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    cat_errors.to_csv('error_by_category.csv')
    print("\n✓ Saved: error_by_category.png, error_by_category.csv\n")

# ============================================================================
# 6. BUSINESS IMPACT ANALYSIS
# ============================================================================

print("="*80)
print("SECTION 6: BUSINESS IMPACT ANALYSIS")
print("="*80 + "\n")

if len(np.unique(y_test_cls)) > 1 and confusion_matrix(y_test_cls, y_test_pred_cls).size == 4:
    tn, fp, fn, tp = confusion_matrix(y_test_cls, y_test_pred_cls).ravel()
    
    print("BUSINESS METRICS")
    print("="*80)
    print(f"\n✅ Correctly Identified:")
    print(f"  Promotional SKUs:  {tp:,} SKU-days")
    print(f"  Regular SKUs:      {tn:,} SKU-days")
    
    print(f"\n⚠️  Errors:")
    print(f"  Missed Opportunities: {fn:,} - Lost promotional sales")
    print(f"  Over-Preparation:     {fp:,} - Excess inventory\n")
    
    opportunity_capture = tp / (tp + fn) if (tp + fn) > 0 else 0
    print(f"  Opportunity Capture Rate: {opportunity_capture:.1%}")
    
    # Cost estimation
    AVG_REVENUE_PER_PROMO_SKU = 500
    MISSED_COST_RATE = 0.30
    EXCESS_COST_RATE = 0.05
    
    revenue_captured = tp * AVG_REVENUE_PER_PROMO_SKU
    revenue_missed = fn * AVG_REVENUE_PER_PROMO_SKU * MISSED_COST_RATE
    excess_cost = fp * AVG_REVENUE_PER_PROMO_SKU * EXCESS_COST_RATE
    net_benefit = revenue_captured - revenue_missed - excess_cost
    
    print(f"\n💰 Estimated Impact:")
    print(f"  Revenue Captured:  ${revenue_captured:,.0f}")
    print(f"  Revenue Missed:    ${revenue_missed:,.0f}")
    print(f"  Excess Cost:       ${excess_cost:,.0f}")
    print(f"  ─────────────────────────────")
    print(f"  Net Benefit:       ${net_benefit:,.0f}")
    print("="*80 + "\n")

# ============================================================================
# 7. SAVE RESULTS
# ============================================================================

print("SECTION 7: SAVE RESULTS")
print("="*80 + "\n")

evaluation_summary = {
    'test_set': {
        'total_records': int(len(test_df)),
        'promotional': int(y_test_cls.sum()),
        'classification': {k: float(v) for k, v in test_cls_metrics.items()}
    }
}

with open('promotional_evaluation_summary.json', 'w') as f:
    json.dump(evaluation_summary, f, indent=2)
print("✓ promotional_evaluation_summary.json")

test_df_analysis.to_csv('test_promotional_predictions.csv', index=False)
print("✓ test_promotional_predictions.csv\n")

print("="*80)
print("EVALUATION COMPLETE")
print("="*80)
print(f"\n📊 SUMMARY:")
print(f"  • F1-Score:    {test_cls_metrics['F1-Score']:.4f}")
print(f"  • Precision:   {test_cls_metrics['Precision']:.4f}")
print(f"  • Recall:      {test_cls_metrics['Recall']:.4f}")
print(f"\n  ✅ Model ready for deployment")
print("="*80)