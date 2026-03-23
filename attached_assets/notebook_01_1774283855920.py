"""
================================================================================
NOTEBOOK 1: DATA PREPARATION - FIXED FOR GROUP CATEGORY DATA
================================================================================
Master Thesis: Predicting Outbound SKU Volume During Sales Events
Author: Nguyen Cong Thang
FPT University - Master of Software Engineering
Date: 2025
================================================================================

CRITICAL: Sales data contains CATEGORY NAMES (e.g., "Men's Street Footwear"),
NOT individual product names. We must:
1. Build category-to-SKU mapping from product metadata
2. Explode each sales transaction to multiple SKU-level records
3. Distribute units_sold proportionally by review counts (weight)

Based on your working code logic.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', '{:.2f}'.format)

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)

print("="*80)
print("DATA PREPARATION - GROUP CATEGORY MAPPING")
print("="*80)
print(f"Random seed: {RANDOM_SEED}\n")

# ============================================================================
# 1. LOAD DATA
# ============================================================================

print("="*80)
print("SECTION 1: DATA LOADING")
print("="*80 + "\n")

SALES_DATA_PATH = 'Adidas US Sales.csv'
PRODUCT_DATA_PATH = 'adidas_usa.csv'

# Load sales data
print("Loading Adidas US Sales Dataset...")
sales_df = pd.read_csv(SALES_DATA_PATH)

# Standardize column name
if 'product' in sales_df.columns:
    sales_df.rename(columns={'product': 'name'}, inplace=True)

print(f"✓ Loaded {len(sales_df):,} sales records")
print(f"\n📊 Unique products in sales (THESE ARE CATEGORY NAMES):")
print(sales_df['name'].value_counts())

# Load product metadata
print(f"\n\nLoading Adidas Product Metadata...")
sku_df = pd.read_csv(PRODUCT_DATA_PATH)

print(f"✓ Loaded {len(sku_df):,} product records")
print(f"  Unique SKUs: {sku_df['sku'].nunique():,}")
print(f"\n📊 SKU breadcrumbs sample:")
print(sku_df['breadcrumbs'].dropna().head(10).tolist())

# ============================================================================
# 2. BUILD CATEGORY-TO-SKU MAPPING
# ============================================================================

print("\n" + "="*80)
print("SECTION 2: BUILD CATEGORY-TO-SKU MAPPING")
print("="*80 + "\n")

# Parse breadcrumbs into list
sku_df['breadcrumbs_list'] = sku_df['breadcrumbs'].fillna('').str.split('/')

print("Building mutually exclusive category groups...\n")

# --------------------
# WOMEN'S FOOTWEAR
# --------------------
print("👟 Women's Footwear...")

women_shoes = sku_df[
    sku_df['breadcrumbs_list'].apply(lambda x: 'women' in [p.lower().strip() for p in x]) &
    sku_df['category'].str.lower().str.contains('shoes|footwear', na=False)
]
women_shoes_set = set(women_shoes['sku'].unique())
print(f"  Total Women's Footwear: {len(women_shoes_set)} SKUs")

# Women Athletic: has run|training|boost in name
women_athletic_shoes = women_shoes[
    women_shoes['name'].str.lower().str.contains('run|training|boost', na=False)
]
women_athletic_set = set(women_athletic_shoes['sku'].unique())
print(f"  → Women's Athletic Footwear: {len(women_athletic_set)} SKUs")

# Women Street = Total - Athletic
women_street_set = women_shoes_set - women_athletic_set
print(f"  → Women's Street Footwear: {len(women_street_set)} SKUs")

# --------------------
# WOMEN'S APPAREL
# --------------------
print("\n👕 Women's Apparel...")

women_apparel = sku_df[
    sku_df['breadcrumbs_list'].apply(lambda x: 'women' in [p.lower().strip() for p in x]) &
    sku_df['category'].str.lower().str.contains('clothing', na=False)
]
women_apparel_set = set(women_apparel['sku'].unique())
print(f"  Women's Apparel: {len(women_apparel_set)} SKUs")

# --------------------
# MEN'S FOOTWEAR
# --------------------
print("\n👟 Men's Footwear...")

men_shoes = sku_df[
    sku_df['breadcrumbs_list'].apply(lambda x: 'men' in [p.lower().strip() for p in x]) &
    sku_df['category'].str.lower().str.contains('shoes|footwear', na=False)
]
men_shoes_set = set(men_shoes['sku'].unique())
print(f"  Total Men's Footwear: {len(men_shoes_set)} SKUs")

# Men Athletic: has run|training|boost in name
men_athletic_shoes = men_shoes[
    men_shoes['name'].str.lower().str.contains('run|training|boost', na=False)
]
men_athletic_set = set(men_athletic_shoes['sku'].unique())
print(f"  → Men's Athletic Footwear: {len(men_athletic_set)} SKUs")

# Men Street = Total - Athletic
men_street_set = men_shoes_set - men_athletic_set
print(f"  → Men's Street Footwear: {len(men_street_set)} SKUs")

# --------------------
# MEN'S APPAREL
# --------------------
print("\n👕 Men's Apparel...")

men_apparel = sku_df[
    sku_df['breadcrumbs_list'].apply(lambda x: 'men' in [p.lower().strip() for p in x]) &
    sku_df['category'].str.lower().str.contains('clothing', na=False)
]
men_apparel_set = set(men_apparel['sku'].unique())
print(f"  Men's Apparel: {len(men_apparel_set)} SKUs")

# --------------------
# CHECK OVERLAPS
# --------------------
print("\n" + "-"*80)
print("OVERLAP CHECK (should all be 0)")
print("-"*80)

overlap_report = {
    "Women_Street_&_Athletic": len(women_street_set.intersection(women_athletic_set)),
    "Women_Street_&_Apparel": len(women_street_set.intersection(women_apparel_set)),
    "Women_Athletic_&_Apparel": len(women_athletic_set.intersection(women_apparel_set)),
    "Men_Street_&_Athletic": len(men_street_set.intersection(men_athletic_set)),
    "Men_Street_&_Apparel": len(men_street_set.intersection(men_apparel_set)),
    "Men_Athletic_&_Apparel": len(men_athletic_set.intersection(men_apparel_set)),
    "Men_Footwear_&_Women_Footwear": len(men_shoes_set.intersection(women_shoes_set))
}

all_ok = True
for overlap_name, count in overlap_report.items():
    status = "✓ OK" if count == 0 else f"⚠ {count} overlaps"
    if count > 0:
        all_ok = False
    print(f"  {overlap_name:35s}: {status}")

if all_ok:
    print("\n✓ All categories are mutually exclusive!")
else:
    print("\n⚠ Warning: Some overlaps detected. Review logic.")

# --------------------
# CREATE GROUP MAPPING (CRITICAL - Must be defined before use!)
# --------------------
print("\n" + "-"*80)
print("FINAL GROUP MAPPING")
print("-"*80)

group_mapping = {
    "Men's Street Footwear": list(men_street_set),
    "Men's Athletic Footwear": list(men_athletic_set),
    "Women's Street Footwear": list(women_street_set),
    "Women's Athletic Footwear": list(women_athletic_set),
    "Men's Apparel": list(men_apparel_set),
    "Women's Apparel": list(women_apparel_set)
}

print("\n📊 Group Mapping Created:")
for k, v in group_mapping.items():
    print(f"  {k:30s}: {len(v):4d} SKUs")

total_mapped = sum(len(v) for v in group_mapping.values())
print(f"\n  Total mapped SKUs: {total_mapped:,}")
print(f"  Total unique SKUs in metadata: {sku_df['sku'].nunique():,}")

# Verify group_mapping is not empty
if not group_mapping or all(len(v) == 0 for v in group_mapping.values()):
    print("\n" + "="*80)
    print("❌ ERROR: group_mapping is empty!")
    print("="*80)
    print("This means no SKUs were found matching the breadcrumb criteria.")
    print("\nPossible causes:")
    print("  1. Breadcrumbs column format different than expected")
    print("  2. Category column has different values")
    print("  3. Keywords (run|training|boost) not found in names")
    print("\nDebugging info:")
    print(f"  Sample breadcrumbs: {sku_df['breadcrumbs'].dropna().head(3).tolist()}")
    print(f"  Sample categories: {sku_df['category'].dropna().head(3).tolist()}")
    print(f"  Sample names: {sku_df['name'].dropna().head(3).tolist()}")
    raise ValueError("group_mapping is empty - cannot proceed with explosion")

print("\n✓ group_mapping successfully created and verified\n")

# ============================================================================
# 3. DETERMINE WEIGHT COLUMN
# ============================================================================

print("\n" + "="*80)
print("SECTION 3: DETERMINE WEIGHT FOR DISTRIBUTION")
print("="*80 + "\n")

if 'reviews_count' in sku_df.columns:
    weight_col = 'reviews_count'
elif 'review_count' in sku_df.columns:
    weight_col = 'review_count'
elif 'average_rating' in sku_df.columns:
    weight_col = 'average_rating'
else:
    weight_col = None

if weight_col:
    print(f"✓ Using '{weight_col}' as weight for distribution")
    sku_weight_df = sku_df[['sku', weight_col]].copy()
    sku_weight_df[weight_col] = sku_weight_df[weight_col].fillna(1)
    print(f"  Weight range: {sku_weight_df[weight_col].min():.0f} - {sku_weight_df[weight_col].max():.0f}")
    print(f"  Weight mean: {sku_weight_df[weight_col].mean():.1f}")
else:
    print("⚠ No weight column found, using equal distribution")
    sku_weight_df = pd.DataFrame({'sku': sku_df['sku'], weight_col: 1})
    weight_col = 'weight'

# ============================================================================
# 4. EXPLODE SALES & DISTRIBUTE BY WEIGHT
# ============================================================================

print("\n" + "="*80)
print("SECTION 4: EXPLODE SALES TO SKU LEVEL")
print("="*80 + "\n")

# CRITICAL: Verify group_mapping exists before proceeding
try:
    group_mapping
    print("✓ group_mapping verified - contains data from Section 2")
except NameError:
    print("❌ ERROR: group_mapping not defined!")
    print("   Section 2 may not have completed successfully.")
    print("   Please check Section 2 output above for errors.")
    raise NameError("group_mapping not defined - Section 2 failed")

# Also verify it's not empty
if not group_mapping or all(len(v) == 0 for v in group_mapping.values()):
    print("❌ ERROR: group_mapping exists but is empty!")
    print("   This means no SKUs matched the category criteria.")
    raise ValueError("group_mapping is empty")

print(f"Processing {len(sales_df):,} group-level transactions...")
print("Each transaction will be exploded into multiple SKU records\n")

rows = []
unmatched_count = 0
unmatched_groups = []

for idx, row in sales_df.iterrows():
    group_name = row['name']
    sku_list = group_mapping.get(group_name, [])
    
    if sku_list:
        # Get weights for this group's SKUs
        weight_df = sku_weight_df[sku_weight_df['sku'].isin(sku_list)].copy()
        weight_df['weight'] = weight_df[weight_col]
        total_weight = weight_df['weight'].sum()
        
        if total_weight == 0:
            total_weight = 1  # Avoid division by zero
        
        # Distribute units_sold proportionally
        for sku in sku_list:
            w = weight_df.loc[weight_df['sku'] == sku, 'weight'].values
            if len(w) > 0:
                w = w[0]
                split_qty = row['units_sold'] * (w / total_weight)
                
                new_row = row.copy()
                new_row['sku'] = sku
                new_row['units_sold'] = split_qty
                rows.append(new_row)
    else:
        unmatched_count += 1
        if group_name not in unmatched_groups:
            unmatched_groups.append(group_name)
        if unmatched_count <= 5:
            print(f"  ⚠ No SKUs found for: '{group_name}'")
    
    # Progress indicator
    if (idx + 1) % 1000 == 0:
        print(f"  Processed {idx + 1:,}/{len(sales_df):,} transactions...")

if len(rows) == 0:
    print("\n" + "="*80)
    print("❌ CRITICAL ERROR: No rows were created!")
    print("="*80)
    print(f"Unmatched groups ({len(unmatched_groups)}):")
    for ug in unmatched_groups[:10]:
        print(f"  - '{ug}'")
    print(f"\nAvailable groups in mapping:")
    for gname in group_mapping.keys():
        print(f"  - '{gname}'")
    print("\n⚠ Group names in sales data don't match mapping keys!")
    print("   Check for spelling differences, extra spaces, or case sensitivity.")
    raise ValueError("No explosion rows created - group name mismatch")

df = pd.DataFrame(rows)

print(f"\n✓ Explosion complete!")
print(f"  Original transactions: {len(sales_df):,}")
print(f"  Exploded records: {len(df):,}")
print(f"  Expansion ratio: {len(df)/len(sales_df):.1f}x")

if unmatched_count > 0:
    print(f"  ⚠ Unmatched: {unmatched_count} transactions")
    if len(unmatched_groups) > 5:
        print(f"    (showing first 5, total: {len(unmatched_groups)} unique groups)")

# Verify volume preservation
original_total = sales_df['units_sold'].sum()
exploded_total = df['units_sold'].sum()
diff = abs(original_total - exploded_total)
diff_pct = (diff / original_total) * 100

print(f"\n📊 Volume preservation check:")
print(f"  Original total: {original_total:,.0f} units")
print(f"  Exploded total: {exploded_total:,.0f} units")
print(f"  Difference: {diff:,.0f} units ({diff_pct:.2f}%)")

if diff_pct < 1.0:
    print(f"  ✓ Volume preserved (< 1% difference)")
else:
    print(f"  ⚠ Warning: Volume difference > 1%")

# ============================================================================
# 5. MERGE WITH PRODUCT METADATA
# ============================================================================

print("\n" + "="*80)
print("SECTION 5: MERGE WITH PRODUCT METADATA")
print("="*80 + "\n")

# Merge exploded sales with SKU metadata
df = df.merge(sku_df[['sku', 'category', 'name', 'selling_price', 'original_price',
                        'average_rating', 'reviews_count', 'breadcrumbs', 'color', 'brand']], 
              on='sku', how='left', suffixes=('', '_product'))

# Handle duplicate columns
if 'name_product' in df.columns:
    df['product_name'] = df['name_product']
    df = df.drop(columns=['name_product'])
elif 'name' in df.columns:
    df = df.rename(columns={'name': 'product_name'})

print(f"✓ Merged dataset shape: {df.shape}")

merge_success = df['selling_price'].notna().sum()
merge_rate = (merge_success / len(df)) * 100
print(f"  Merge success rate: {merge_rate:.1f}%")

# ============================================================================
# 6. FEATURE ENGINEERING
# ============================================================================

print("\n" + "="*80)
print("SECTION 6: FEATURE ENGINEERING")
print("="*80 + "\n")

# Add category_group from sales group name
print("6.1 Adding category_group...")
sku_to_group = {}
for group_name, sku_list in group_mapping.items():
    for sku in sku_list:
        sku_to_group[sku] = group_name

df['category_group'] = df['sku'].map(sku_to_group)
print(f"  ✓ Category groups assigned")
print(df['category_group'].value_counts())

# Active flag
print("\n6.2 Creating sku_active_flag...")
df['sku_active_flag'] = np.where(df['units_sold'] > 0, 1, 0)
print(f"  Active rate: {df['sku_active_flag'].mean():.2%}")

# Date features
print("\n6.3 Creating temporal features...")
df['invoice_date'] = pd.to_datetime(df['invoice_date'])
df['date'] = df['invoice_date']
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month
df['day_of_week'] = df['date'].dt.dayofweek
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
df['quarter'] = df['date'].dt.quarter
df['season'] = df['date'].dt.month % 12 // 3 + 1
print(f"  ✓ Temporal features created")

# Historical sales
print("\n6.4 Creating historical_sales...")
sku_sales = df.groupby('sku')['units_sold'].sum().reset_index()
sku_sales = sku_sales.rename(columns={'units_sold': 'historical_sales'})
df = df.merge(sku_sales, on='sku', how='left')
df['historical_sales'] = df['historical_sales'].fillna(0)
print(f"  ✓ Historical sales calculated")

# Discount rate with proper type conversion
print("\n6.5 Creating discount_rate...")
if 'selling_price' in df.columns and 'original_price' in df.columns:
    # Convert price columns to numeric, handling any string values
    df['selling_price'] = pd.to_numeric(df['selling_price'].astype(str).str.replace('$',''), errors='coerce')
    df['original_price'] = pd.to_numeric(df['original_price'].astype(str).str.replace('$',''), errors='coerce')
    
    # Calculate discount rate, handling NaN values
    df['discount_rate'] = (1 - df['selling_price'] / df['original_price']).clip(0, 1)
    df['discount_rate'] = df['discount_rate'].fillna(0)
    print(f"  Mean discount: {df['discount_rate'].mean():.2%}")
else:
    df['discount_rate'] = 0
    print(f"  ⚠ Price columns not found, set to 0")

# Lag features
print("\n6.6 Creating lag features...")
df = df.sort_values(['sku', 'date'])
for lag in [7, 30]:
    df[f'sales_lag_{lag}'] = df.groupby('sku')['units_sold'].shift(lag).fillna(0)
    print(f"  ✓ sales_lag_{lag} created")

# Promotional events
print("\n6.7 Creating promotional flags...")
promotional_periods = []
for year in range(df['date'].min().year, df['date'].max().year + 1):
    promotional_periods.extend([
        (f'{year}-01-01', f'{year}-01-05', f'New Year {year}'),
        (f'{year}-03-15', f'{year}-03-21', f'Spring Sale {year}'),
        (f'{year}-08-01', f'{year}-08-15', f'Back to School {year}'),
        (f'{year}-11-25', f'{year}-11-28', f'Black Friday {year}'),
        (f'{year}-12-20', f'{year}-12-26', f'Holiday Sale {year}'),
    ])

df['is_promotional'] = 0
df['event_name'] = 'Regular'

for start, end, name in promotional_periods:
    try:
        mask = (df['date'] >= start) & (df['date'] <= end)
        df.loc[mask, 'is_promotional'] = 1
        df.loc[mask, 'event_name'] = name
    except:
        continue

promo_rate = df['is_promotional'].mean()
print(f"  ✓ Promotional rate: {promo_rate:.2%}")

# ============================================================================
# 7. DATA VALIDATION & EDA
# ============================================================================

print("\n" + "="*80)
print("SECTION 7: DATA VALIDATION")
print("="*80 + "\n")

print(f"Final dataset shape: {df.shape}")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"Unique SKUs: {df['sku'].nunique():,}")
print(f"Active rate: {df['sku_active_flag'].mean():.2%}")

# Category distribution
print("\n📊 Category distribution:")
print(df.groupby('category_group').agg({
    'sku': 'nunique',
    'units_sold': 'sum'
}).rename(columns={'sku': 'Unique SKUs', 'units_sold': 'Total Units'}))

# Missing values
print("\n📋 Missing values:")
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
if len(missing) > 0:
    for col, count in missing.items():
        print(f"  {col}: {count:,} ({count/len(df)*100:.1f}%)")
else:
    print("  ✓ No missing values in key columns")

# Visualize category distribution
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: By records
category_counts = df['category_group'].value_counts()
axes[0].barh(category_counts.index, category_counts.values, color='steelblue', edgecolor='black')
axes[0].set_xlabel('Number of Records')
axes[0].set_title('Records by Category')
axes[0].grid(True, alpha=0.3, axis='x')

# Plot 2: By units sold
category_sales = df.groupby('category_group')['units_sold'].sum().sort_values(ascending=True)
axes[1].barh(category_sales.index, category_sales.values, color='coral', edgecolor='black')
axes[1].set_xlabel('Total Units Sold')
axes[1].set_title('Sales Volume by Category')
axes[1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('sku_category_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✓ Category distribution plot saved")

# ============================================================================
# 8. EXPORT PROCESSED DATA
# ============================================================================

print("\n" + "="*80)
print("SECTION 8: EXPORT PROCESSED DATA")
print("="*80 + "\n")

# Rename sku to sku_id for consistency
df = df.rename(columns={'sku': 'sku_id'})

# Save
df.to_csv('processed_data.csv', index=False)
print(f"✓ Saved: processed_data.csv ({df.shape})")

df.to_pickle('processed_data.pkl')
print(f"✓ Saved: processed_data.pkl (faster loading)")

# Save metadata
metadata = {
    'total_records': int(len(df)),
    'unique_skus': int(df['sku_id'].nunique()),
    'date_range': f"{df['date'].min().date()} to {df['date'].max().date()}",
    'expansion_ratio': float(len(df) / len(sales_df)),
    'categories': list(df['category_group'].unique()),
    'active_rate': float(df['sku_active_flag'].mean()),
    'promotional_rate': float(df['is_promotional'].mean())
}

import json
with open('data_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"✓ Saved: data_metadata.json")

print("\n" + "="*80)
print("DATA PREPARATION COMPLETE ✓")
print("="*80)
print(f"\n📊 Summary:")
print(f"  • Original group transactions: {len(sales_df):,}")
print(f"  • Exploded SKU records: {len(df):,}")
print(f"  • Expansion ratio: {metadata['expansion_ratio']:.1f}x")
print(f"  • Unique SKUs: {metadata['unique_skus']:,}")
print(f"  • Categories: {len(metadata['categories'])}")
print(f"  • All categories mutually exclusive: {'YES' if all_ok else 'NO'}")
print(f"  • Volume preserved: {'YES' if diff_pct < 1.0 else 'CHECK'}")
print("\nNext: Run Notebook 2 for model training")
print("="*80)