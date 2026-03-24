import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class DataProcessor:
    def __init__(self):
        self.processed_data = None
        self.processing_log = []

    def log_step(self, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.processing_log.append(f"[{timestamp}] {message}")

    # =========================================================================
    # ORIGINAL METHODS (backward compat)
    # =========================================================================

    def clean_sales_data(self, sales_data):
        try:
            self.log_step("Starting sales data cleaning")
            cleaned_data = sales_data.copy()
            cleaned_data.columns = cleaned_data.columns.str.strip()

            date_columns = ['Invoice Date', 'Date', 'invoice_date', 'date', 'InvoiceDate']
            for col in date_columns:
                if col in cleaned_data.columns:
                    try:
                        cleaned_data[col] = pd.to_datetime(cleaned_data[col], errors='coerce')
                        if col != 'Invoice Date':
                            cleaned_data = cleaned_data.rename(columns={col: 'Invoice Date'})
                        break
                    except:
                        continue

            numeric_columns = ['Total Sales', 'Units Sold', 'Price per Unit', 'Operating Profit']
            for col in numeric_columns:
                if col in cleaned_data.columns:
                    if cleaned_data[col].dtype == 'object':
                        cleaned_data[col] = cleaned_data[col].astype(str).str.replace('$', '').str.replace(',', '')
                        cleaned_data[col] = pd.to_numeric(cleaned_data[col], errors='coerce')

            initial_rows = len(cleaned_data)
            cleaned_data = cleaned_data.dropna(how='all')
            removed_rows = initial_rows - len(cleaned_data)
            if removed_rows > 0:
                self.log_step(f"Removed {removed_rows} completely empty rows")

            for col in numeric_columns:
                if col in cleaned_data.columns:
                    missing_count = cleaned_data[col].isnull().sum()
                    if missing_count > 0:
                        cleaned_data[col] = cleaned_data[col].fillna(0)

            self.log_step(f"Sales data cleaning completed. Final shape: {cleaned_data.shape}")
            return cleaned_data
        except Exception as e:
            self.log_step(f"Error in sales data cleaning: {str(e)}")
            return sales_data

    def clean_product_metadata(self, product_data):
        try:
            self.log_step("Starting product metadata cleaning")
            cleaned_data = product_data.copy()
            cleaned_data.columns = cleaned_data.columns.str.strip()

            product_id_columns = ['Product', 'product', 'ProductName', 'product_name', 'SKU', 'sku']
            for col in product_id_columns:
                if col in cleaned_data.columns:
                    if col != 'Product':
                        cleaned_data = cleaned_data.rename(columns={col: 'Product'})
                    break

            if 'Product' in cleaned_data.columns:
                cleaned_data['Product'] = cleaned_data['Product'].astype(str).str.strip()

            price_columns = ['Price', 'price', 'retail_price', 'Retail Price']
            for col in price_columns:
                if col in cleaned_data.columns:
                    if cleaned_data[col].dtype == 'object':
                        cleaned_data[col] = cleaned_data[col].astype(str).str.replace('$', '').str.replace(',', '')
                        cleaned_data[col] = pd.to_numeric(cleaned_data[col], errors='coerce')
                    if col != 'Price':
                        cleaned_data = cleaned_data.rename(columns={col: 'Price'})
                    break

            if 'Product' in cleaned_data.columns:
                initial_rows = len(cleaned_data)
                cleaned_data = cleaned_data.drop_duplicates(subset=['Product'], keep='first')
                removed_duplicates = initial_rows - len(cleaned_data)
                if removed_duplicates > 0:
                    self.log_step(f"Removed {removed_duplicates} duplicate products")

            self.log_step(f"Product metadata cleaning completed. Final shape: {cleaned_data.shape}")
            return cleaned_data
        except Exception as e:
            self.log_step(f"Error in product metadata cleaning: {str(e)}")
            return product_data

    def integrate_data(self, sales_data, product_metadata):
        try:
            self.log_step("Starting data integration")
            clean_sales = self.clean_sales_data(sales_data)
            clean_products = self.clean_product_metadata(product_metadata)

            if 'Product' in clean_sales.columns and 'Product' in clean_products.columns:
                integrated_data = clean_sales.merge(
                    clean_products, on='Product', how='left', suffixes=('_sales', '_product')
                )
                self.log_step("Data integration completed")
            else:
                integrated_data = clean_sales

            integrated_data = self.create_features(integrated_data)
            self.processed_data = integrated_data
            return integrated_data
        except Exception as e:
            self.log_step(f"Error in data integration: {str(e)}")
            return sales_data

    def create_features(self, data):
        try:
            feature_data = data.copy()
            if 'Invoice Date' in feature_data.columns:
                feature_data['Invoice Date'] = pd.to_datetime(feature_data['Invoice Date'], errors='coerce')
                feature_data['Year'] = feature_data['Invoice Date'].dt.year
                feature_data['Month'] = feature_data['Invoice Date'].dt.month
                feature_data['Day'] = feature_data['Invoice Date'].dt.day
                feature_data['DayOfWeek'] = feature_data['Invoice Date'].dt.dayofweek
                feature_data['Quarter'] = feature_data['Invoice Date'].dt.quarter
                feature_data['WeekOfYear'] = feature_data['Invoice Date'].dt.isocalendar().week.astype(int)
                feature_data['IsWeekend'] = feature_data['DayOfWeek'].isin([5, 6]).astype(int)

            if 'Total Sales' in feature_data.columns and 'Units Sold' in feature_data.columns:
                feature_data['Revenue_Per_Unit'] = np.where(
                    feature_data['Units Sold'] > 0,
                    feature_data['Total Sales'] / feature_data['Units Sold'], 0
                )

            if 'State' in feature_data.columns:
                feature_data['Region_Group'] = self.categorize_regions(feature_data['State'])

            if 'Sales Method' in feature_data.columns:
                feature_data['Is_Online'] = feature_data['Sales Method'].str.contains('Online', case=False, na=False).astype(int)
                feature_data['Is_InStore'] = feature_data['Sales Method'].str.contains('In-store', case=False, na=False).astype(int)

            self.log_step(f"Feature engineering completed. Final shape: {feature_data.shape}")
            return feature_data
        except Exception as e:
            self.log_step(f"Error in feature creation: {str(e)}")
            return data

    def categorize_regions(self, states):
        region_mapping = {
            'Northeast': ['ME', 'NH', 'VT', 'MA', 'RI', 'CT', 'NY', 'NJ', 'PA'],
            'Southeast': ['DE', 'MD', 'DC', 'VA', 'WV', 'KY', 'TN', 'NC', 'SC', 'GA', 'FL', 'AL', 'MS', 'AR', 'LA'],
            'Midwest': ['OH', 'MI', 'IN', 'WI', 'IL', 'MN', 'IA', 'MO', 'ND', 'SD', 'NE', 'KS'],
            'Southwest': ['TX', 'OK', 'NM', 'AZ'],
            'West': ['CO', 'WY', 'MT', 'ID', 'WA', 'OR', 'UT', 'NV', 'CA', 'AK', 'HI']
        }
        regions = []
        for state in states.astype(str):
            state_code = state.strip().upper()
            found = 'Other'
            for region, state_list in region_mapping.items():
                if state_code in state_list:
                    found = region
                    break
            regions.append(found)
        return regions

    def get_data_quality_report(self):
        if self.processed_data is None:
            return "No processed data available"
        report = []
        report.append(f"Dataset Shape: {self.processed_data.shape}")
        missing_values = self.processed_data.isnull().sum()
        for col, missing in missing_values.items():
            if missing > 0:
                pct_missing = (missing / len(self.processed_data)) * 100
                report.append(f"{col}: {missing} ({pct_missing:.1f}%)")
        return "\n".join(report)

    def export_processed_data(self, filename=None):
        if self.processed_data is None:
            return "No processed data available for export"
        if filename is None:
            filename = f"processed_warehouse_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        try:
            self.processed_data.to_csv(filename, index=False)
            return f"Data exported successfully to {filename}"
        except Exception as e:
            return f"Error exporting data: {str(e)}"

    # =========================================================================
    # NEW METHODS — NB1 PIPELINE: SKU-LEVEL EXPLOSION
    # =========================================================================

    def build_group_mapping(self, sku_df):
        """
        Build category-to-SKU mapping from product breadcrumbs.
        Returns dict: { category_group_name: [sku, ...] }
        Matches NB1 Section 2 logic.
        """
        df = sku_df.copy()

        # Parse breadcrumbs
        if 'breadcrumbs' in df.columns:
            df['breadcrumbs_list'] = df['breadcrumbs'].fillna('').str.split('/')
        else:
            df['breadcrumbs_list'] = df.apply(lambda _: [], axis=1)

        # Detect name column
        name_col = 'name' if 'name' in df.columns else (
            'product_name' if 'product_name' in df.columns else None
        )
        # Detect category column
        cat_col = 'category' if 'category' in df.columns else None
        # SKU column
        sku_col = 'sku' if 'sku' in df.columns else df.columns[0]

        def has_breadcrumb(blist, keyword):
            return any(keyword in p.lower().strip() for p in blist)

        def name_contains(names_series, keywords):
            if name_col is None:
                return pd.Series([False] * len(df))
            return names_series.str.lower().str.contains('|'.join(keywords), na=False)

        def cat_contains(cat_series, keywords):
            if cat_col is None:
                return pd.Series([True] * len(df))
            return cat_series.str.lower().str.contains('|'.join(keywords), na=False)

        # Women's footwear
        women_shoes = df[
            df['breadcrumbs_list'].apply(lambda x: has_breadcrumb(x, 'women')) &
            cat_contains(df[cat_col] if cat_col else pd.Series([''] * len(df)), ['shoes', 'footwear'])
        ]
        women_shoes_set = set(women_shoes[sku_col].unique())

        women_athletic = women_shoes[
            name_contains(women_shoes[name_col] if name_col else pd.Series([''] * len(women_shoes)), ['run', 'training', 'boost'])
        ]
        women_athletic_set = set(women_athletic[sku_col].unique())
        women_street_set = women_shoes_set - women_athletic_set

        # Women's apparel
        women_apparel = df[
            df['breadcrumbs_list'].apply(lambda x: has_breadcrumb(x, 'women')) &
            cat_contains(df[cat_col] if cat_col else pd.Series([''] * len(df)), ['clothing', 'apparel'])
        ]
        women_apparel_set = set(women_apparel[sku_col].unique())

        # Men's footwear
        men_shoes = df[
            df['breadcrumbs_list'].apply(lambda x: has_breadcrumb(x, 'men')) &
            ~df['breadcrumbs_list'].apply(lambda x: has_breadcrumb(x, 'women')) &
            cat_contains(df[cat_col] if cat_col else pd.Series([''] * len(df)), ['shoes', 'footwear'])
        ]
        men_shoes_set = set(men_shoes[sku_col].unique())

        men_athletic = men_shoes[
            name_contains(men_shoes[name_col] if name_col else pd.Series([''] * len(men_shoes)), ['run', 'training', 'boost'])
        ]
        men_athletic_set = set(men_athletic[sku_col].unique())
        men_street_set = men_shoes_set - men_athletic_set

        # Men's apparel
        men_apparel = df[
            df['breadcrumbs_list'].apply(lambda x: has_breadcrumb(x, 'men')) &
            ~df['breadcrumbs_list'].apply(lambda x: has_breadcrumb(x, 'women')) &
            cat_contains(df[cat_col] if cat_col else pd.Series([''] * len(df)), ['clothing', 'apparel'])
        ]
        men_apparel_set = set(men_apparel[sku_col].unique())

        group_mapping = {
            "Men's Street Footwear": list(men_street_set),
            "Men's Athletic Footwear": list(men_athletic_set),
            "Women's Street Footwear": list(women_street_set),
            "Women's Athletic Footwear": list(women_athletic_set),
            "Men's Apparel": list(men_apparel_set),
            "Women's Apparel": list(women_apparel_set),
        }

        total_mapped = sum(len(v) for v in group_mapping.values())

        # --- Fallback: use name/category column when breadcrumbs produce nothing ---
        if total_mapped == 0 and name_col:
            self.log_step("Breadcrumb mapping empty — falling back to name-based classification")
            names_lower = df[name_col].str.lower().fillna('')

            def _match(gender_kws, type_kws):
                g_mask = names_lower.str.contains('|'.join(gender_kws), na=False)
                t_mask = names_lower.str.contains('|'.join(type_kws), na=False)
                return set(df[g_mask & t_mask][sku_col].unique())

            m_set  = _match(['men', 'male', "men's"],  ['.*'])  # broad men
            w_set  = _match(['women', 'female', "women's"], ['.*'])  # broad women
            both   = m_set & w_set

            men_shoe_f  = _match(['men', 'male'],  ['shoe', 'sneaker', 'boost', 'run', 'trainer', 'foot', 'ultra']) - w_set
            men_app_f   = _match(['men', 'male'],  ['shirt', 'short', 'pant', 'jacket', 'hoodie', 'tee', 'apparel', 'wear', 'track']) - w_set
            wom_shoe_f  = _match(['women', 'female'], ['shoe', 'sneaker', 'boost', 'run', 'trainer', 'foot', 'ultra']) - m_set
            wom_app_f   = _match(['women', 'female'], ['shirt', 'short', 'pant', 'jacket', 'hoodie', 'tee', 'apparel', 'wear', 'track']) - m_set

            # Athletic vs street split for footwear
            ath_kws = ['run', 'training', 'boost', 'ultra', 'athletic']
            men_ath_f = set(df[df[sku_col].isin(men_shoe_f) &
                               names_lower.str.contains('|'.join(ath_kws), na=False)][sku_col])
            men_str_f = men_shoe_f - men_ath_f
            wom_ath_f = set(df[df[sku_col].isin(wom_shoe_f) &
                               names_lower.str.contains('|'.join(ath_kws), na=False)][sku_col])
            wom_str_f = wom_shoe_f - wom_ath_f

            # If still all empty, distribute all SKUs equally across 6 groups
            fallback_total = sum(len(s) for s in [men_str_f, men_ath_f, men_app_f, wom_str_f, wom_ath_f, wom_app_f])
            if fallback_total == 0:
                all_skus = list(df[sku_col].unique())
                n = len(all_skus)
                chunk = max(1, n // 6)
                groups = [all_skus[i:i+chunk] for i in range(0, n, chunk)]
                while len(groups) < 6:
                    groups.append([])
                men_str_f, men_ath_f, wom_str_f, wom_ath_f, men_app_f, wom_app_f = (
                    set(groups[0]), set(groups[1]), set(groups[2]),
                    set(groups[3]), set(groups[4]), set(groups[5])
                )
                self.log_step("All fallbacks empty — distributed SKUs equally across 6 groups")

            group_mapping = {
                "Men's Street Footwear":   list(men_str_f),
                "Men's Athletic Footwear": list(men_ath_f),
                "Women's Street Footwear": list(wom_str_f),
                "Women's Athletic Footwear": list(wom_ath_f),
                "Men's Apparel":           list(men_app_f),
                "Women's Apparel":         list(wom_app_f),
            }

        self.log_step(f"Group mapping built: {sum(len(v) for v in group_mapping.values())} total SKUs")
        return group_mapping

    def explode_to_sku_level(self, sales_df, sku_df, max_rows=300_000):
        """
        Explode category-level sales transactions to individual SKU records.
        Distributes units_sold proportionally by reviews_count (or equal weight).
        Matches NB1 Sections 3-4.

        Returns (exploded_df, group_mapping, log_messages)
        """
        logs = []

        # --- Detect columns in sales_df ---
        sd = sales_df.copy()
        sd.columns = sd.columns.str.strip()

        # Category group column
        cat_col_s = next((c for c in ['Product', 'product', 'name'] if c in sd.columns), None)
        if cat_col_s is None:
            return None, {}, ["❌ Không tìm thấy cột category (Product/name) trong sales data."]
        if cat_col_s != 'name':
            sd = sd.rename(columns={cat_col_s: 'name'})

        # Date column
        date_col_s = next((c for c in ['Invoice Date', 'invoice_date', 'date', 'Date'] if c in sd.columns), None)
        if date_col_s:
            sd[date_col_s] = pd.to_datetime(sd[date_col_s], errors='coerce')
            if date_col_s != 'invoice_date':
                sd = sd.rename(columns={date_col_s: 'invoice_date'})

        # Units sold column
        qty_col = next((c for c in ['Units Sold', 'units_sold', 'quantity'] if c in sd.columns), None)
        if qty_col and qty_col != 'units_sold':
            sd = sd.rename(columns={qty_col: 'units_sold'})
        elif qty_col is None:
            sd['units_sold'] = 1

        # Convert units_sold to numeric
        if sd['units_sold'].dtype == object:
            sd['units_sold'] = sd['units_sold'].astype(str).str.replace(',', '').str.replace('$', '')
            sd['units_sold'] = pd.to_numeric(sd['units_sold'], errors='coerce').fillna(0)

        # --- Build group mapping ---
        logs.append("🔧 Đang build category→SKU mapping từ breadcrumbs...")
        group_mapping = self.build_group_mapping(sku_df)

        for k, v in group_mapping.items():
            logs.append(f"  {k}: {len(v)} SKUs")

        total_mapped = sum(len(v) for v in group_mapping.values())
        if total_mapped == 0:
            logs.append("⚠️ Không map được SKU nào từ breadcrumbs. Kiểm tra cột breadcrumbs/category trong product metadata.")
            return None, group_mapping, logs

        # --- Detect weight column ---
        sku_df2 = sku_df.copy()
        sku_col = 'sku' if 'sku' in sku_df2.columns else sku_df2.columns[0]
        weight_col = next((c for c in ['reviews_count', 'review_count', 'average_rating'] if c in sku_df2.columns), None)

        if weight_col:
            sku_weight = sku_df2[[sku_col, weight_col]].copy()
            sku_weight[weight_col] = pd.to_numeric(sku_weight[weight_col], errors='coerce').fillna(1)
            logs.append(f"✅ Dùng '{weight_col}' làm trọng số phân phối")
        else:
            sku_weight = pd.DataFrame({sku_col: sku_df2[sku_col], 'weight_eq': 1})
            weight_col = 'weight_eq'
            logs.append("ℹ️ Không có cột weight → phân phối đều")

        # --- Explode (vectorised — no nested Python loops) ---
        logs.append(f"💥 Đang explode {len(sd):,} giao dịch → SKU records...")

        # Build sku_map DataFrame: [group_name, sku_id, weight]
        sku_map_rows = []
        for group_name, sku_list in group_mapping.items():
            if not sku_list:
                continue
            w_sub = sku_weight[sku_weight[sku_col].isin(sku_list)].copy()
            if w_sub.empty:
                continue
            total_w = w_sub[weight_col].sum()
            if total_w == 0:
                w_sub = w_sub.copy()
                w_sub[weight_col] = 1
                total_w = len(w_sub)
            w_sub['_norm_weight'] = w_sub[weight_col] / total_w
            w_sub['_group_name'] = group_name
            w_sub = w_sub.rename(columns={sku_col: 'sku_id'})
            sku_map_rows.append(w_sub[['_group_name', 'sku_id', '_norm_weight']])

        if not sku_map_rows:
            logs.append("❌ Không tạo được SKU mapping. Kiểm tra cột breadcrumbs/category trong product metadata.")
            return None, group_mapping, logs

        sku_map_df = pd.concat(sku_map_rows, ignore_index=True)

        # Add row index to sd to preserve identity during merge
        sd = sd.reset_index(drop=True)
        sd['_row_id'] = sd.index

        # Merge sales rows with sku_map on group name
        merged = sd.merge(sku_map_df, left_on='name', right_on='_group_name', how='inner')
        unmatched = len(sd) - merged['_row_id'].nunique()

        if merged.empty:
            logs.append("❌ Không tạo được row nào. Group names trong sales data có thể không khớp.")
            logs.append(f"  Unique groups in sales: {list(sd['name'].unique()[:5])}")
            logs.append(f"  Available in mapping: {list(group_mapping.keys())}")
            return None, group_mapping, logs

        # Scale units_sold by normalised weight
        merged['units_sold'] = merged['units_sold'] * merged['_norm_weight']
        merged = merged.drop(columns=['_group_name', '_norm_weight', '_row_id'])

        # Memory guard — sample if too large
        if len(merged) > max_rows:
            logs.append(f"⚠️ Đã đạt giới hạn {max_rows:,} records — sample ngẫu nhiên.")
            merged = merged.sample(n=max_rows, random_state=42).reset_index(drop=True)

        exploded_df = merged

        # Verify volume preservation
        orig_total = sd['units_sold'].sum()
        exploded_total = exploded_df['units_sold'].sum()
        diff_pct = abs(orig_total - exploded_total) / max(orig_total, 1) * 100

        logs.append(f"✅ Explosion hoàn tất: {len(exploded_df):,} records ({len(sd):,} → {len(exploded_df):,})")
        logs.append(f"   Volume preserved: {diff_pct:.2f}% sai lệch ({'OK' if diff_pct < 5 else 'CHECK'})")
        if unmatched > 0:
            logs.append(f"   ⚠️ {unmatched} transactions không có SKU matching")

        self.log_step(f"Explosion done: {len(exploded_df):,} records")
        return exploded_df, group_mapping, logs

    def engineer_sku_features(self, df, sku_df=None, group_mapping=None):
        """
        Add time features, lag features, promotional flags, and product features.
        Matches NB1 Section 6.
        """
        df = df.copy()

        # --- Date features ---
        date_col = next((c for c in ['invoice_date', 'date', 'Invoice Date'] if c in df.columns), None)
        if date_col:
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
            df['date'] = df[date_col]
            df['year'] = df['date'].dt.year
            df['month'] = df['date'].dt.month
            df['day'] = df['date'].dt.day
            df['day_of_week'] = df['date'].dt.dayofweek
            df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
            df['quarter'] = df['date'].dt.quarter
            df['season'] = df['date'].dt.month % 12 // 3 + 1

        # --- Category group ---
        if group_mapping and 'sku_id' in df.columns:
            sku_to_group = {}
            for group_name, sku_list in group_mapping.items():
                for sku in sku_list:
                    sku_to_group[sku] = group_name
            df['category_group'] = df['sku_id'].map(sku_to_group).fillna('Unknown')

        # --- Merge product metadata features ---
        if sku_df is not None and 'sku_id' in df.columns:
            sku_col = 'sku' if 'sku' in sku_df.columns else sku_df.columns[0]
            keep_cols = [sku_col]
            for c in ['category', 'color', 'brand', 'reviews_count', 'average_rating',
                      'selling_price', 'original_price']:
                if c in sku_df.columns:
                    keep_cols.append(c)

            sku_meta = sku_df[keep_cols].drop_duplicates(subset=[sku_col])
            df = df.merge(sku_meta, left_on='sku_id', right_on=sku_col, how='left')
            if sku_col != 'sku_id' and sku_col in df.columns:
                df = df.drop(columns=[sku_col])

            # Discount rate
            if 'selling_price' in df.columns and 'original_price' in df.columns:
                df['selling_price'] = pd.to_numeric(
                    df['selling_price'].astype(str).str.replace('$', ''), errors='coerce')
                df['original_price'] = pd.to_numeric(
                    df['original_price'].astype(str).str.replace('$', ''), errors='coerce')
                df['discount_rate'] = (
                    1 - df['selling_price'] / df['original_price'].replace(0, np.nan)
                ).clip(0, 1).fillna(0)
            else:
                df['discount_rate'] = 0

            if 'reviews_count' in df.columns:
                df['reviews_count'] = pd.to_numeric(df['reviews_count'], errors='coerce').fillna(0)
            if 'average_rating' in df.columns:
                df['average_rating'] = pd.to_numeric(df['average_rating'], errors='coerce').fillna(0)

        # --- Historical SKU sales ---
        if 'sku_id' in df.columns and 'units_sold' in df.columns:
            sku_hist = df.groupby('sku_id')['units_sold'].sum().rename('historical_sales')
            df = df.merge(sku_hist, on='sku_id', how='left')

        # --- Lag features (per SKU, sorted by date) ---
        if 'sku_id' in df.columns and 'date' in df.columns and 'units_sold' in df.columns:
            df = df.sort_values(['sku_id', 'date'])
            for lag in [7, 30]:
                df[f'sales_lag_{lag}'] = (
                    df.groupby('sku_id')['units_sold']
                    .shift(lag)
                    .fillna(0)
                )
            df['rolling_7'] = (
                df.groupby('sku_id')['units_sold']
                .transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
                .fillna(0)
            )

        # --- Promotional flags (date-based) ---
        if 'date' in df.columns:
            df['is_promotional'] = 0
            df['event_name'] = 'Regular'
            min_year = int(df['date'].dt.year.min())
            max_year = int(df['date'].dt.year.max())
            for year in range(min_year, max_year + 1):
                promo_periods = [
                    (f'{year}-01-01', f'{year}-01-05', f'New Year {year}'),
                    (f'{year}-03-15', f'{year}-03-21', f'Spring Sale {year}'),
                    (f'{year}-08-01', f'{year}-08-15', f'Back to School {year}'),
                    (f'{year}-11-25', f'{year}-11-28', f'Black Friday {year}'),
                    (f'{year}-12-20', f'{year}-12-26', f'Holiday Sale {year}'),
                ]
                for start, end, name in promo_periods:
                    try:
                        mask = (df['date'] >= pd.Timestamp(start)) & (df['date'] <= pd.Timestamp(end))
                        df.loc[mask, 'is_promotional'] = 1
                        df.loc[mask, 'event_name'] = name
                    except:
                        continue

            promo_rate = df['is_promotional'].mean()
            self.log_step(f"Promotional rate: {promo_rate:.2%}")

        # --- Normalize column names from sales_df ---
        rename_map = {
            'Region': 'region', 'State': 'state', 'City': 'city',
            'Retailer': 'retailer', 'Sales Method': 'sales_method',
            'Price per Unit': 'price_per_unit',
            'Total Sales': 'total_sales',
        }
        for old, new in rename_map.items():
            if old in df.columns and new not in df.columns:
                df = df.rename(columns={old: new})

        # Fill missing strings
        for col in ['region', 'state', 'city', 'retailer', 'sales_method',
                    'category_group', 'color', 'brand', 'category']:
            if col in df.columns:
                df[col] = df[col].fillna('Unknown').astype(str)

        self.log_step(f"Feature engineering done. Shape: {df.shape}")
        return df
