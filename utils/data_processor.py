import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DataProcessor:
    """
    Data processing utility for warehouse management system
    Handles data integration, cleaning, and feature engineering
    """
    
    def __init__(self):
        self.processed_data = None
        self.processing_log = []
    
    def log_step(self, message):
        """Log processing steps"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.processing_log.append(f"[{timestamp}] {message}")
    
    def clean_sales_data(self, sales_data):
        """
        Clean and standardize sales data
        """
        try:
            self.log_step("Starting sales data cleaning")
            
            # Make a copy to avoid modifying original data
            cleaned_data = sales_data.copy()
            
            # Standardize column names (remove extra spaces, make consistent)
            cleaned_data.columns = cleaned_data.columns.str.strip()
            
            # Handle common date column variations
            date_columns = ['Invoice Date', 'Date', 'invoice_date', 'date', 'InvoiceDate']
            for col in date_columns:
                if col in cleaned_data.columns:
                    try:
                        cleaned_data[col] = pd.to_datetime(cleaned_data[col], errors='coerce')
                        # Rename to standard format
                        if col != 'Invoice Date':
                            cleaned_data = cleaned_data.rename(columns={col: 'Invoice Date'})
                        break
                    except:
                        continue
            
            # Handle numeric columns
            numeric_columns = ['Total Sales', 'Units Sold', 'Price per Unit', 'Operating Profit']
            for col in numeric_columns:
                if col in cleaned_data.columns:
                    # Remove currency symbols and convert to numeric
                    if cleaned_data[col].dtype == 'object':
                        cleaned_data[col] = cleaned_data[col].astype(str).str.replace('$', '').str.replace(',', '')
                        cleaned_data[col] = pd.to_numeric(cleaned_data[col], errors='coerce')
            
            # Remove rows with all NaN values
            initial_rows = len(cleaned_data)
            cleaned_data = cleaned_data.dropna(how='all')
            removed_rows = initial_rows - len(cleaned_data)
            
            if removed_rows > 0:
                self.log_step(f"Removed {removed_rows} completely empty rows")
            
            # Fill missing numeric values with 0 where appropriate
            for col in numeric_columns:
                if col in cleaned_data.columns:
                    missing_count = cleaned_data[col].isnull().sum()
                    if missing_count > 0:
                        cleaned_data[col] = cleaned_data[col].fillna(0)
                        self.log_step(f"Filled {missing_count} missing values in {col} with 0")
            
            self.log_step(f"Sales data cleaning completed. Final shape: {cleaned_data.shape}")
            return cleaned_data
            
        except Exception as e:
            self.log_step(f"Error in sales data cleaning: {str(e)}")
            return sales_data
    
    def clean_product_metadata(self, product_data):
        """
        Clean and standardize product metadata
        """
        try:
            self.log_step("Starting product metadata cleaning")
            
            # Make a copy
            cleaned_data = product_data.copy()
            
            # Standardize column names
            cleaned_data.columns = cleaned_data.columns.str.strip()
            
            # Handle common product identification columns
            product_id_columns = ['Product', 'product', 'ProductName', 'product_name', 'SKU', 'sku']
            for col in product_id_columns:
                if col in cleaned_data.columns:
                    if col != 'Product':
                        cleaned_data = cleaned_data.rename(columns={col: 'Product'})
                    break
            
            # Clean product names (remove extra spaces, standardize case)
            if 'Product' in cleaned_data.columns:
                cleaned_data['Product'] = cleaned_data['Product'].astype(str).str.strip()
            
            # Handle price columns
            price_columns = ['Price', 'price', 'retail_price', 'Retail Price']
            for col in price_columns:
                if col in cleaned_data.columns:
                    if cleaned_data[col].dtype == 'object':
                        cleaned_data[col] = cleaned_data[col].astype(str).str.replace('$', '').str.replace(',', '')
                        cleaned_data[col] = pd.to_numeric(cleaned_data[col], errors='coerce')
                    if col != 'Price':
                        cleaned_data = cleaned_data.rename(columns={col: 'Price'})
                    break
            
            # Remove duplicate products (keep first occurrence)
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
        """
        Integrate sales data with product metadata
        """
        try:
            self.log_step("Starting data integration")
            
            # Clean both datasets first
            clean_sales = self.clean_sales_data(sales_data)
            clean_products = self.clean_product_metadata(product_metadata)
            
            # Perform the merge
            if 'Product' in clean_sales.columns and 'Product' in clean_products.columns:
                # Left join to keep all sales records
                integrated_data = clean_sales.merge(
                    clean_products,
                    on='Product',
                    how='left',
                    suffixes=('_sales', '_product')
                )
                
                # Log integration results
                total_sales_records = len(clean_sales)
                matched_records = len(integrated_data[integrated_data['Product'].notna()])
                match_rate = (matched_records / total_sales_records) * 100
                
                self.log_step(f"Data integration completed")
                self.log_step(f"Total sales records: {total_sales_records}")
                self.log_step(f"Matched records: {matched_records}")
                self.log_step(f"Match rate: {match_rate:.1f}%")
                
            else:
                self.log_step("Warning: Could not find 'Product' column in both datasets")
                integrated_data = clean_sales
            
            # Add additional features
            integrated_data = self.create_features(integrated_data)
            
            self.processed_data = integrated_data
            return integrated_data
            
        except Exception as e:
            self.log_step(f"Error in data integration: {str(e)}")
            return sales_data
    
    def create_features(self, data):
        """
        Create additional features for ML modeling
        """
        try:
            self.log_step("Creating additional features")
            
            feature_data = data.copy()
            
            # Date-based features
            if 'Invoice Date' in feature_data.columns:
                # Ensure datetime format
                feature_data['Invoice Date'] = pd.to_datetime(feature_data['Invoice Date'], errors='coerce')
                
                # Extract date components
                feature_data['Year'] = feature_data['Invoice Date'].dt.year
                feature_data['Month'] = feature_data['Invoice Date'].dt.month
                feature_data['Day'] = feature_data['Invoice Date'].dt.day
                feature_data['DayOfWeek'] = feature_data['Invoice Date'].dt.dayofweek
                feature_data['Quarter'] = feature_data['Invoice Date'].dt.quarter
                feature_data['WeekOfYear'] = feature_data['Invoice Date'].dt.isocalendar().week
                
                # Binary features for weekends/holidays
                feature_data['IsWeekend'] = feature_data['DayOfWeek'].isin([5, 6]).astype(int)
                
                self.log_step("Created date-based features")
            
            # Sales-based features
            if 'Total Sales' in feature_data.columns and 'Units Sold' in feature_data.columns:
                # Revenue per unit (handle division by zero)
                feature_data['Revenue_Per_Unit'] = np.where(
                    feature_data['Units Sold'] > 0,
                    feature_data['Total Sales'] / feature_data['Units Sold'],
                    0
                )
                
                self.log_step("Created sales-based features")
            
            # Profit margin features
            if 'Operating Profit' in feature_data.columns and 'Total Sales' in feature_data.columns:
                feature_data['Profit_Margin'] = np.where(
                    feature_data['Total Sales'] > 0,
                    (feature_data['Operating Profit'] / feature_data['Total Sales']) * 100,
                    0
                )
                
                self.log_step("Created profit margin features")
            
            # Product category features (if available)
            if 'Product' in feature_data.columns:
                # Create product category based on product names
                feature_data['Product_Category'] = self.categorize_products(feature_data['Product'])
                self.log_step("Created product category features")
            
            # Regional features (if available)
            if 'State' in feature_data.columns:
                # Create regional groupings
                feature_data['Region'] = self.categorize_regions(feature_data['State'])
                self.log_step("Created regional features")
            
            # Sales method features (if available)
            if 'Sales Method' in feature_data.columns:
                # Binary encoding for sales methods
                feature_data['Is_Online'] = feature_data['Sales Method'].str.contains('Online', case=False, na=False).astype(int)
                feature_data['Is_InStore'] = feature_data['Sales Method'].str.contains('In-store', case=False, na=False).astype(int)
                self.log_step("Created sales method features")
            
            self.log_step(f"Feature engineering completed. Final shape: {feature_data.shape}")
            return feature_data
            
        except Exception as e:
            self.log_step(f"Error in feature creation: {str(e)}")
            return data
    
    def categorize_products(self, products):
        """
        Categorize products based on product names
        """
        try:
            categories = []
            for product in products.astype(str):
                product_lower = product.lower()
                
                if any(word in product_lower for word in ['shoe', 'sneaker', 'boot', 'sandal']):
                    categories.append('Footwear')
                elif any(word in product_lower for word in ['shirt', 'tee', 'top', 'jersey']):
                    categories.append('Apparel_Top')
                elif any(word in product_lower for word in ['pant', 'short', 'trouser']):
                    categories.append('Apparel_Bottom')
                elif any(word in product_lower for word in ['bag', 'backpack', 'purse']):
                    categories.append('Accessories')
                elif any(word in product_lower for word in ['hat', 'cap', 'beanie']):
                    categories.append('Headwear')
                else:
                    categories.append('Other')
                    
            return categories
            
        except Exception as e:
            self.log_step(f"Error in product categorization: {str(e)}")
            return ['Other'] * len(products)
    
    def categorize_regions(self, states):
        """
        Categorize states into regions
        """
        try:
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
                region_found = False
                
                for region, state_list in region_mapping.items():
                    if state_code in state_list:
                        regions.append(region)
                        region_found = True
                        break
                
                if not region_found:
                    regions.append('Other')
            
            return regions
            
        except Exception as e:
            self.log_step(f"Error in region categorization: {str(e)}")
            return ['Other'] * len(states)
    
    def get_data_quality_report(self):
        """
        Generate a data quality report
        """
        if self.processed_data is None:
            return "No processed data available"
        
        report = []
        report.append("DATA QUALITY REPORT")
        report.append("=" * 30)
        report.append(f"Dataset Shape: {self.processed_data.shape}")
        report.append(f"Total Records: {len(self.processed_data):,}")
        report.append(f"Total Features: {len(self.processed_data.columns)}")
        report.append("")
        
        # Missing values analysis
        report.append("MISSING VALUES:")
        report.append("-" * 20)
        missing_values = self.processed_data.isnull().sum()
        for col, missing in missing_values.items():
            if missing > 0:
                pct_missing = (missing / len(self.processed_data)) * 100
                report.append(f"{col}: {missing} ({pct_missing:.1f}%)")
        
        # Data types
        report.append("")
        report.append("DATA TYPES:")
        report.append("-" * 15)
        dtype_counts = self.processed_data.dtypes.value_counts()
        for dtype, count in dtype_counts.items():
            report.append(f"{dtype}: {count} columns")
        
        # Processing log
        report.append("")
        report.append("PROCESSING LOG:")
        report.append("-" * 20)
        for log_entry in self.processing_log:
            report.append(log_entry)
        
        return "\n".join(report)
    
    def export_processed_data(self, filename=None):
        """
        Export processed data to CSV
        """
        if self.processed_data is None:
            return "No processed data available for export"
        
        if filename is None:
            filename = f"processed_warehouse_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        try:
            self.processed_data.to_csv(filename, index=False)
            return f"Data exported successfully to {filename}"
        except Exception as e:
            return f"Error exporting data: {str(e)}"
