"""
Data processing pipeline for laptop price prediction.
"""

import pandas as pd
import numpy as np
import re
from typing import Tuple, Dict, Any
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split
# Data validation schema (simplified without pandera)
VALID_COMPANIES = [
    'Apple', 'HP', 'Acer', 'Asus', 'Dell', 'Lenovo', 'Chuwi', 'MSI', 
    'Microsoft', 'Toshiba', 'Huawei', 'Xiaomi', 'Vero', 'Razer', 
    'Mediacom', 'Samsung', 'Google', 'Fujitsu', 'LG'
]

VALID_TYPES = [
    'Ultrabook', 'Notebook', 'Netbook', 'Gaming', '2 in 1 Convertible', 'Workstation'
]

VALID_OS = ['Mac', 'Others/No OS/Linux']

VALID_CPU_BRANDS = ['Intel', 'AMD', 'Samsung', 'Apple']

VALID_GPU_BRANDS = ['Intel', 'AMD', 'Nvidia', 'ARM']

class LaptopDataProcessor:
    """Data processing pipeline for laptop price prediction."""
    
    def __init__(self):
        self.column_transformer = None
        self.scaler = None
        self.feature_columns = None
        
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess the raw data."""
        print("Starting data cleaning...")
        
        # Create a copy to avoid modifying original
        df_clean = df.copy()
        
        # Rename columns to match expected format
        column_mapping = {
            'Manufacturer': 'Company',
            'Category': 'TypeName', 
            'Screen Size': 'Inches',
            'Screen': 'ScreenResolution',
            'CPU': 'Cpu',
            'RAM': 'Ram',
            ' Storage': 'Memory',
            'GPU': 'Gpu',
            'Operating System': 'OpSys',
            'Weight': 'Weight',
            'Price': 'Price'
        }
        
        df_clean = df_clean.rename(columns=column_mapping)
        
        # Drop unnecessary columns
        columns_to_drop = ['Model Name', 'Operating System Version']
        df_clean = df_clean.drop(columns=[col for col in columns_to_drop if col in df_clean.columns])
        
        # Clean Inches column
        df_clean['Inches'] = df_clean['Inches'].str.replace('"', '').astype(float)
        
        # Clean RAM column
        df_clean["Ram"] = df_clean["Ram"].str.replace("GB", "").astype("int")
        
        # Clean Weight column
        df_clean["Weight"] = df_clean["Weight"].str.replace("kg", "").str.replace("s", "")
        df_clean["Weight"] = pd.to_numeric(df_clean["Weight"], errors='coerce')
        df_clean["Weight"] = df_clean["Weight"].fillna(df_clean["Weight"].median())
        
        # Fix unrealistic prices - scale down by 1000
        df_clean["Price"] = df_clean["Price"] / 1000
        
        # Extract features
        df_clean = self._extract_features(df_clean)
        
        print(f"Data cleaning completed. Shape: {df_clean.shape}")
        return df_clean
    
    def _extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract additional features from the data."""
        # Extract Touchscreen feature
        df["Touchscreen"] = df["ScreenResolution"].apply(
            lambda x: 1 if "Touchscreen" in str(x) else 0
        )
        
        # Extract IPS feature
        df['Ips'] = df['ScreenResolution'].apply(
            lambda x: 1 if 'IPS' in str(x) else 0
        )
        
        # Extract screen resolution and calculate PPI
        def extract_resolution(res_str):
            try:
                pattern = r'(\d+)x(\d+)'
                match = re.search(pattern, str(res_str))
                if match:
                    return int(match.group(1)), int(match.group(2))
                return 0, 0
            except:
                return 0, 0
        
        resolutions = df["ScreenResolution"].apply(extract_resolution)
        df["x_res"] = resolutions.apply(lambda x: x[0])
        df["y_res"] = resolutions.apply(lambda x: x[1])
        df["ppi"] = np.sqrt(df["x_res"]**2 + df["y_res"]**2) / df["Inches"]
        
        # Process CPU information
        df["Cpu Name"] = df["Cpu"].apply(lambda x: " ".join(str(x).split()[0:3]))
        
        def fetch_processor(text):
            text = str(text)
            if text in ["Intel Core i5", "Intel Core i7", "Intel Core i3"]:
                return text
            else:
                if text.startswith("Intel"):
                    return "Other Intel Processor"
                else:
                    return "AMD Processor"
        
        df["cpu Brand"] = df["Cpu Name"].apply(fetch_processor)
        
        # Process Memory column
        def process_memory(memory_str):
            memory_str = str(memory_str)
            hdd = 0
            ssd = 0
            
            if 'HDD' in memory_str:
                hdd_match = re.search(r'(\d+)\s*GB?\s*HDD', memory_str)
                if hdd_match:
                    hdd = int(hdd_match.group(1))
            
            if 'SSD' in memory_str:
                ssd_match = re.search(r'(\d+)\s*GB?\s*SSD', memory_str)
                if ssd_match:
                    ssd = int(ssd_match.group(1))
            
            if 'Flash Storage' in memory_str:
                flash_match = re.search(r'(\d+)\s*GB?\s*Flash Storage', memory_str)
                if flash_match:
                    ssd = int(flash_match.group(1))
            
            return hdd, ssd
        
        memory_results = df['Memory'].apply(process_memory)
        df['HDD'] = memory_results.apply(lambda x: x[0])
        df['SSD'] = memory_results.apply(lambda x: x[1])
        
        # Process GPU information
        df["Gpu Brand"] = df["Gpu"].apply(lambda x: str(x).split()[0])
        df = df[df["Gpu Brand"] != "ARM"]
        
        # Process Operating System
        def cat_os(inp):
            inp = str(inp)
            if inp in ['Windows 10', 'Windows 7', 'Windows 10 S']:
                return 'Windows'
            elif inp in ['macOS', 'Mac OS X']:
                return 'Mac'
            else:
                return 'Others/No OS/Linux'
        
        df["OpSys"] = df["OpSys"].apply(cat_os)
        
        # Drop intermediate columns
        df.drop(["ScreenResolution", "Cpu", "x_res", "y_res", "Cpu Name", "Memory", "Gpu"], 
                axis=1, inplace=True)
        
        return df
    
    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare features and target for modeling."""
        # Separate features and target
        X = df.drop("Price", axis=1)
        y = np.log(df["Price"])  # Log transform for better distribution
        
        # Store feature columns
        self.feature_columns = X.columns.tolist()
        
        # Encode categorical variables
        categorical_columns = ["Company", "TypeName", "OpSys", "cpu Brand", "Gpu Brand"]
        categorical_columns = [col for col in categorical_columns if col in X.columns]
        
        self.column_transformer = ColumnTransformer([
            ("oencoder", OrdinalEncoder(), categorical_columns)
        ], remainder="passthrough")
        
        X_encoded = self.column_transformer.fit_transform(X)
        X_encoded = pd.DataFrame(X_encoded, columns=self.feature_columns)
        
        return X_encoded, y
    
    def split_data(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> Tuple:
        """Split data into train and test sets."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled
    
    def validate_data(self, df: pd.DataFrame) -> bool:
        """Validate data using basic checks."""
        try:
            # Basic validation checks
            if df.empty:
                print("Data validation failed: Empty dataset")
                return False
            
            # Check required columns
            required_cols = ['Company', 'TypeName', 'Inches', 'Ram', 'OpSys', 'Weight', 'Price']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                print(f"Data validation failed: Missing columns {missing_cols}")
                return False
            
            print(f"Data validation passed: {len(df)} rows processed")
            return True
        except Exception as e:
            print(f"Data validation failed: {e}")
            return False
