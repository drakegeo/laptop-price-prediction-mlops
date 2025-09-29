#!/usr/bin/env python3
"""
Laptop Price Prediction Script
=============================

This script performs comprehensive laptop price prediction using machine learning.
It includes data cleaning, exploratory data analysis, model training, and prediction.
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
import numpy as np
import pickle
import re
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, make_scorer
from xgboost import XGBRegressor

# Suppress warnings
warnings.filterwarnings("ignore")

class LaptopPricePredictor:
    """
    A comprehensive class for laptop price prediction using machine learning.
    """
    
    def __init__(self, data_path="../mlops_version/data/laptop_data_combined.csv"):
        """
        Initialize the LaptopPricePredictor with data path.
        
        Args:
            data_path (str): Path to the laptop data CSV file
        """
        self.data_path = data_path
        self.df = None
        self.x = None
        self.y = None
        self.xtrain = None
        self.xtest = None
        self.ytrain = None
        self.ytest = None
        self.xtrain_scaled = None
        self.xtest_scaled = None
        self.ct = None
        self.sc = None
        self.best_model = None
        self.models = {}
        self.results = {}
        
    def load_data(self):
        """Load the dataset from CSV file."""
        print("Loading dataset...")
        self.df = pd.read_csv(self.data_path)
        print(f"Dataset loaded successfully!")
        print(f"Shape: {self.df.shape}")
        return self.df
    
    def basic_info(self):
        """Display basic information about the dataset."""
        print("\n" + "="*50)
        print("BASIC UNDERSTANDING OF DATASET")
        print("="*50)
        
        print(f"Total Number of records/rows: {self.df.shape[0]}")
        print(f"Total Number of columns: {self.df.shape[1]}")
        print(f"\nColumn names: {list(self.df.columns)}")
        
        print("\nDataset Info:")
        print(self.df.info())
        
        print(f"\nDuplicate rows: {self.df.duplicated().sum()}")
        print(f"Null values:\n{self.df.isnull().sum()}")
        
        return self.df.head()
    
    def clean_data(self):
        """Clean and preprocess the dataset."""
        print("\n" + "="*50)
        print("DATA CLEANING")
        print("="*50)
        
        # Create a copy to avoid modifying original
        self.df = self.df.copy()
        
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
        
        self.df = self.df.rename(columns=column_mapping)
        print("Renamed columns to match expected format")
        
        # Drop unnecessary columns
        columns_to_drop = ['Model Name', 'Operating System Version']
        self.df = self.df.drop(columns=[col for col in columns_to_drop if col in self.df.columns])
        print("Dropped unnecessary columns")
        
        # Clean Inches column (remove quotes and convert to float)
        self.df['Inches'] = self.df['Inches'].str.replace('"', '').astype(float)
        print("Cleaned Inches column")
        
        # Clean RAM column (remove 'GB' and convert to int)
        self.df["Ram"] = self.df["Ram"].str.replace("GB", "").astype("int")
        print("Cleaned RAM column")
        
        # Clean Weight column (remove 'kg' and convert to float)
        self.df["Weight"] = self.df["Weight"].str.replace("kg", "").str.replace("s", "")
        # Handle any remaining non-numeric values
        self.df["Weight"] = pd.to_numeric(self.df["Weight"], errors='coerce')
        # Fill any NaN values with median
        self.df["Weight"] = self.df["Weight"].fillna(self.df["Weight"].median())
        print("Cleaned Weight column")
        
        # Fix unrealistic prices - scale down by 1000 to make them realistic
        self.df["Price"] = self.df["Price"] / 1000
        print("Scaled down prices to realistic values")
        
        # Extract Touchscreen feature
        self.df["Touchscreen"] = self.df["ScreenResolution"].apply(
            lambda x: 1 if "Touchscreen" in str(x) else 0
        )
        print("Extracted Touchscreen feature")
        
        # Extract IPS feature
        self.df['Ips'] = self.df['ScreenResolution'].apply(
            lambda x: 1 if 'IPS' in str(x) else 0
        )
        print("Extracted IPS feature")
        
        # Extract screen resolution
        def extract_resolution(res_str):
            try:
                # Look for patterns like "1920x1080" or "2560x1600"
                import re
                pattern = r'(\d+)x(\d+)'
                match = re.search(pattern, str(res_str))
                if match:
                    return int(match.group(1)), int(match.group(2))
                return 0, 0
            except:
                return 0, 0
        
        resolutions = self.df["ScreenResolution"].apply(extract_resolution)
        self.df["x_res"] = resolutions.apply(lambda x: x[0])
        self.df["y_res"] = resolutions.apply(lambda x: x[1])
        print("Extracted screen resolution")
        
        # Calculate PPI (Pixels Per Inch)
        self.df["ppi"] = np.sqrt(self.df["x_res"]**2 + self.df["y_res"]**2) / self.df["Inches"]
        print("Calculated PPI")
        
        # Process CPU information
        self.df["Cpu Name"] = self.df["Cpu"].apply(lambda x: " ".join(str(x).split()[0:3]))
        
        def fetch_processor(text):
            text = str(text)
            if text in ["Intel Core i5", "Intel Core i7", "Intel Core i3"]:
                return text
            else:
                if text.startswith("Intel"):
                    return "Other Intel Processor"
                else:
                    return "AMD Processor"
        
        self.df["cpu Brand"] = self.df["Cpu Name"].apply(fetch_processor)
        print("Processed CPU information")
        
        # Drop intermediate columns
        self.df.drop(["ScreenResolution", "Cpu", "x_res", "y_res", "Cpu Name"], 
                     axis=1, inplace=True)
        print("Dropped intermediate columns")
        
        # Process Memory column - simplified approach
        def process_memory(memory_str):
            """Process memory string to extract HDD and SSD values."""
            memory_str = str(memory_str)
            hdd = 0
            ssd = 0
            
            # Look for HDD patterns
            if 'HDD' in memory_str:
                hdd_match = re.search(r'(\d+)\s*GB?\s*HDD', memory_str)
                if hdd_match:
                    hdd = int(hdd_match.group(1))
            
            # Look for SSD patterns
            if 'SSD' in memory_str:
                ssd_match = re.search(r'(\d+)\s*GB?\s*SSD', memory_str)
                if ssd_match:
                    ssd = int(ssd_match.group(1))
            
            # Look for Flash Storage patterns
            if 'Flash Storage' in memory_str:
                flash_match = re.search(r'(\d+)\s*GB?\s*Flash Storage', memory_str)
                if flash_match:
                    ssd = int(flash_match.group(1))  # Treat Flash Storage as SSD
            
            return hdd, ssd
        
        # Apply memory processing
        memory_results = self.df['Memory'].apply(process_memory)
        self.df['HDD'] = memory_results.apply(lambda x: x[0])
        self.df['SSD'] = memory_results.apply(lambda x: x[1])
        
        # Drop the original memory column
        self.df.drop(columns=['Memory'], inplace=True)
        print("Processed memory information")
        
        # Process GPU information
        self.df["Gpu Brand"] = self.df["Gpu"].apply(lambda x: str(x).split()[0])
        self.df = self.df[self.df["Gpu Brand"] != "ARM"]
        self.df.drop(["Gpu"], axis=1, inplace=True)
        print("Processed GPU information")
        
        # Process Operating System
        def cat_os(inp):
            inp = str(inp)
            if inp in ['Windows 10', 'Windows 7', 'Windows 10 S']:
                return 'Windows'
            elif inp in ['macOS', 'Mac OS X']:
                return 'Mac'
            else:
                return 'Others/No OS/Linux'
        
        self.df["OpSys"] = self.df["OpSys"].apply(cat_os)
        print("Processed Operating System information")
        
        print("Data cleaning completed!")
        return self.df.head()
    
    def exploratory_data_analysis(self):
        """Perform exploratory data analysis and create visualizations."""
        print("\n" + "="*50)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        # Skip all plotting for now
        print("Skipping visualizations for faster execution...")
        
        # Just show basic statistics
        print("\nDataset shape after cleaning:", self.df.shape)
        print("\nColumn data types:")
        print(self.df.dtypes)
        
        # Show correlation for numerical columns only
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 1:
            print(f"\nCorrelation matrix for numerical columns:")
            print(self.df[numerical_cols].corr())
        
        print("Exploratory data analysis completed!")
    
    def prepare_data_for_modeling(self):
        """Prepare data for machine learning modeling."""
        print("\n" + "="*50)
        print("PREPARING DATA FOR MODELING")
        print("="*50)
        
        # Separate features and target
        self.x = self.df.drop("Price", axis=1)
        self.y = np.log(self.df["Price"])  # Log transform for better distribution
        print("Separated features and target variable")
        print(f"Features shape: {self.x.shape}")
        print(f"Target shape: {self.y.shape}")
        
        # Encode categorical variables
        categorical_columns = ["Company", "TypeName", "OpSys", "cpu Brand", "Gpu Brand"]
        # Filter to only include columns that exist
        categorical_columns = [col for col in categorical_columns if col in self.x.columns]
        
        self.ct = ColumnTransformer([
            ("oencoder", OrdinalEncoder(), categorical_columns)
        ], remainder="passthrough")
        
        self.x = self.ct.fit_transform(self.x)
        print("Encoded categorical variables")
        print(f"Encoded features shape: {self.x.shape}")
        
        # Split data into train/validation/test (60/20/20)
        # First split: 80% train+val, 20% test
        self.xtrain_val, self.xtest, self.ytrain_val, self.ytest, train_val_idx, test_idx = train_test_split(
            self.x, self.y, range(len(self.x)), random_state=123, test_size=0.15
        )
        
        # Second split: 60% train, 20% validation (from the 80%)
        self.xtrain, self.xval, self.ytrain, self.yval, train_idx, val_idx = train_test_split(
            self.xtrain_val, self.ytrain_val, train_val_idx, random_state=123, test_size=0.10  # 0.25 of 80% = 20% of total
        )
        
        print("Split data into training, validation, and testing sets")
        print(f"Training set size: {self.xtrain.shape[0]} (60%)")
        print(f"Validation set size: {self.xval.shape[0]} (20%)")
        print(f"Testing set size: {self.xtest.shape[0]} (20%)")
        
        # Store validation data for inference testing
        self.validation_data = {
            'x': self.xval,
            'y': self.yval,
            'original_df': self.df.iloc[val_idx] if hasattr(self, 'df') else None
        }
        
        # Store indices for later use
        self.train_idx = train_idx
        self.val_idx = val_idx
        self.test_idx = test_idx
        
        # Scale features
        self.sc = StandardScaler()
        self.xtrain_scaled = self.sc.fit_transform(self.xtrain)
        self.xval_scaled = self.sc.transform(self.xval)
        self.xtest_scaled = self.sc.transform(self.xtest)
        print("Scaled features for algorithms that require scaling")
        
        return self.xtrain, self.xtest, self.ytrain, self.ytest
    
    def train_models(self):
        """Train multiple machine learning models."""
        print("\n" + "="*50)
        print("TRAINING MACHINE LEARNING MODELS")
        print("="*50)
        
        # Initialize models
        self.models = {
            'LinearRegression': LinearRegression(),
            'KNeighborsRegressor': KNeighborsRegressor(),
            'DecisionTreeRegressor': DecisionTreeRegressor(),
            'RandomForestRegressor': RandomForestRegressor(),
            'SVR': SVR(),
            'GradientBoostingRegressor': GradientBoostingRegressor(),
            'AdaBoostRegressor': AdaBoostRegressor(),
            'XGBRegressor': XGBRegressor()
        }
        
        # Results storage
        r2_train = []
        r2_test = []
        rmse = []
        
        def model_build(model, use_scaling=False):
            """Build and evaluate a model."""
            if use_scaling:
                model.fit(self.xtrain_scaled, self.ytrain)
                ytrain_pred = model.predict(self.xtrain_scaled)
                ytest_pred = model.predict(self.xtest_scaled)
            else:
                model.fit(self.xtrain, self.ytrain)
                ytrain_pred = model.predict(self.xtrain)
                ytest_pred = model.predict(self.xtest)
            
            train_score = r2_score(self.ytrain, ytrain_pred)
            test_score = r2_score(self.ytest, ytest_pred)
            rmse_score = round(np.sqrt(mean_squared_error(self.ytest, ytest_pred)), 2)
            
            r2_train.append(train_score)
            r2_test.append(test_score)
            rmse.append(rmse_score)
            
            print(f"\n{model.__class__.__name__}")
            print(f"Training Accuracy: {train_score:.4f}")
            print(f"Testing Accuracy: {test_score:.4f}")
            print(f"RMSE: {rmse_score}")
            
            return train_score, test_score, rmse_score
        
        # Train models that require scaling
        scaling_models = ['LinearRegression', 'KNeighborsRegressor', 'SVR']
        for name in scaling_models:
            model_build(self.models[name], use_scaling=True)
        
        # Train models that don't require scaling
        non_scaling_models = ['DecisionTreeRegressor', 'RandomForestRegressor', 
                             'GradientBoostingRegressor', 'AdaBoostRegressor', 'XGBRegressor']
        for name in non_scaling_models:
            model_build(self.models[name], use_scaling=False)
        
        # Create results dataframe
        self.results = pd.DataFrame({
            "Algorithms": list(self.models.keys()),
            "Training Score": r2_train,
            "Testing Score": r2_test,
            "RMSE": rmse
        })
        
        print("\n" + "="*50)
        print("MODEL COMPARISON RESULTS")
        print("="*50)
        print(self.results)
        
        return self.results
    
    def hyperparameter_tuning(self):
        """Perform hyperparameter tuning for the best models."""
        print("\n" + "="*50)
        print("HYPERPARAMETER TUNING")
        print("="*50)
        
        r2_scorer = make_scorer(r2_score)
        
        # Random Forest tuning
        print("Tuning Random Forest...")
        rf_param_grid = {
            'n_estimators': [25, 50, 100],
            'max_depth': [5, 10, 15],
            'min_samples_split': [5, 6, 8, 10, 15, 12],
            'min_samples_leaf': [1, 2, 4, 5, 6, 8],
            'max_features': ['auto', 'sqrt', 'log2', 0.5, 0.75]
        }
        
        rf_g = RandomizedSearchCV(
            RandomForestRegressor(), 
            param_distributions=rf_param_grid, 
            cv=10, 
            scoring=r2_scorer, 
            n_jobs=1, 
            random_state=42
        )
        rf_g.fit(self.xtrain, self.ytrain)
        
        print(f"Best Random Forest parameters: {rf_g.best_params_}")
        rf_train_score = r2_score(self.ytrain, rf_g.predict(self.xtrain))
        rf_test_score = r2_score(self.ytest, rf_g.predict(self.xtest))
        print(f"Random Forest - Train: {rf_train_score:.4f}, Test: {rf_test_score:.4f}")
        
        # Gradient Boosting tuning
        print("\nTuning Gradient Boosting...")
        gb_param_grid = {
            'n_estimators': range(100, 601, 100)
        }
        
        gb_g = RandomizedSearchCV(
            GradientBoostingRegressor(), 
            param_distributions=gb_param_grid, 
            cv=10, 
            scoring=r2_scorer, 
            n_jobs=1, 
            random_state=42
        )
        gb_g.fit(self.xtrain, self.ytrain)
        
        print(f"Best Gradient Boosting parameters: {gb_g.best_params_}")
        gb_train_score = r2_score(self.ytrain, gb_g.predict(self.xtrain))
        gb_test_score = r2_score(self.ytest, gb_g.predict(self.xtest))
        print(f"Gradient Boosting - Train: {gb_train_score:.4f}, Test: {gb_test_score:.4f}")
        
        # XGBoost tuning
        print("\nTuning XGBoost...")
        xg_param_dist = {
            'n_estimators': np.arange(50, 201, 10),
            'learning_rate': np.linspace(0.01, 0.2, 20),
            'max_depth': np.arange(3, 8)
        }
        
        xg_g = RandomizedSearchCV(
            XGBRegressor(), 
            param_distributions=xg_param_dist, 
            cv=10, 
            scoring=r2_scorer, 
            n_jobs=1, 
            random_state=42
        )
        xg_g.fit(self.xtrain, self.ytrain)
        
        print(f"Best XGBoost parameters: {xg_g.best_params_}")
        xg_train_score = r2_score(self.ytrain, xg_g.predict(self.xtrain))
        xg_test_score = r2_score(self.ytest, xg_g.predict(self.xtest))
        print(f"XGBoost - Train: {xg_train_score:.4f}, Test: {xg_test_score:.4f}")
        
        # Select best model
        tuned_scores = {
            'RandomForest': rf_test_score,
            'GradientBoosting': gb_test_score,
            'XGBoost': xg_test_score
        }
        
        best_model_name = max(tuned_scores, key=tuned_scores.get)
        print(f"\nBest tuned model: {best_model_name} with score: {tuned_scores[best_model_name]:.4f}")
        
        # Store best model
        if best_model_name == 'RandomForest':
            self.best_model = rf_g
        elif best_model_name == 'GradientBoosting':
            self.best_model = gb_g
        else:
            self.best_model = xg_g
        
        return self.best_model
    
    def save_models(self):
        """Save the trained models and preprocessors."""
        print("\n" + "="*50)
        print("SAVING MODELS")
        print("="*50)
        
        if self.best_model is None:
            print("No model to save. Please train models first.")
            return
        
        # Save the best model
        with open("model.pkl", "wb") as f:
            pickle.dump(self.best_model, f)
        print("Saved best model to model.pkl")
        
        # Save the column transformer
        with open("ct.pkl", "wb") as f:
            pickle.dump(self.ct, f)
        print("Saved column transformer to ct.pkl")
        
        # Save the dataset for reference
        with open("df.pkl", "wb") as f:
            pickle.dump(self.df, f)
        print("Saved processed dataset to df.pkl")
        
        # Save the data splits
        data_splits = {
            'train': {
                'x': self.xtrain,
                'y': self.ytrain,
                'x_scaled': self.xtrain_scaled,
                'indices': getattr(self, 'train_idx', None)
            },
            'validation': {
                'x': self.xval,
                'y': self.yval,
                'x_scaled': self.xval_scaled,
                'indices': getattr(self, 'val_idx', None)
            },
            'test': {
                'x': self.xtest,
                'y': self.ytest,
                'x_scaled': self.xtest_scaled,
                'indices': getattr(self, 'test_idx', None)
            },
            'scaler': self.sc,
            'split_info': {
                'train_size': len(self.xtrain),
                'val_size': len(self.xval),
                'test_size': len(self.xtest),
                'total_size': len(self.df),
                'train_pct': len(self.xtrain) / len(self.df) * 100,
                'val_pct': len(self.xval) / len(self.df) * 100,
                'test_pct': len(self.xtest) / len(self.df) * 100
            }
        }
        
        with open("data_splits.pkl", "wb") as f:
            pickle.dump(data_splits, f)
        print("Saved data splits to data_splits.pkl")
        
        print("All models and preprocessors saved successfully!")
    
    def test_inference_on_validation_set(self):
        """Test inference on validation set to simulate real-world predictions."""
        print("\n" + "="*50)
        print("INFERENCE TESTING ON VALIDATION SET")
        print("="*50)
        
        if not hasattr(self, 'validation_data') or self.validation_data is None:
            print("No validation data available for inference testing")
            return
        
        # Test inference on validation set
        validation_df = self.validation_data['original_df']
        if validation_df is None:
            print("Original validation data not available")
            return
        
        print(f"Testing inference on {len(validation_df)} validation samples...")
        
        # Test a few samples
        sample_indices = np.random.choice(len(validation_df), min(5, len(validation_df)), replace=False)
        
        total_error = 0
        predictions = []
        
        for i, idx in enumerate(sample_indices):
            # Get original laptop specs
            laptop_row = validation_df.iloc[idx]
            actual_price = laptop_row['Price']
            
            # Prepare specs for prediction (exclude Price)
            laptop_specs = laptop_row.drop('Price').to_dict()
            
            # Make prediction
            predicted_price = self.predict_price(laptop_specs)
            
            if predicted_price:
                error = abs(predicted_price - actual_price) / actual_price * 100
                total_error += error
                predictions.append({
                    'actual': actual_price,
                    'predicted': predicted_price,
                    'error_pct': error
                })
                
                print(f"\nSample {i+1}:")
                print(f"  Company: {laptop_specs['Company']}")
                print(f"  Type: {laptop_specs['TypeName']}")
                print(f"  RAM: {laptop_specs['Ram']}GB")
                print(f"  SSD: {laptop_specs['SSD']}GB")
                print(f"  Actual Price: ${actual_price:.2f}")
                print(f"  Predicted Price: ${predicted_price:.2f}")
                print(f"  Error: {error:.1f}%")
        
        if predictions:
            avg_error = total_error / len(predictions)
            print(f"\n" + "="*50)
            print(f"INFERENCE TEST RESULTS")
            print(f"Average Error: {avg_error:.1f}%")
            print(f"Tested on {len(predictions)} samples")
            print("="*50)
        
        return predictions
    
    def predict_price(self, sample_data):
        """
        Predict laptop price for given sample data.
        
        Args:
            sample_data (dict): Dictionary containing laptop specifications
            
        Returns:
            float: Predicted price
        """
        if self.best_model is None or self.ct is None:
            print("Models not trained yet. Please run the full pipeline first.")
            return None
        
        # Convert to DataFrame
        sample_df = pd.DataFrame([sample_data])
        
        # Transform the data
        sample_transformed = self.ct.transform(sample_df)
        
        # Make prediction
        log_prediction = self.best_model.predict(sample_transformed)
        original_prediction = np.exp(log_prediction)
        
        return original_prediction[0]
    
    def run_full_pipeline(self):
        """Run the complete laptop price prediction pipeline."""
        print("="*60)
        print("LAPTOP PRICE PREDICTION PIPELINE")
        print("="*60)
        
        # Load data
        self.load_data()
        
        # Basic information
        self.basic_info()
        
        # Clean data
        self.clean_data()
        
        # Exploratory data analysis
        self.exploratory_data_analysis()
        
        # Prepare data for modeling
        self.prepare_data_for_modeling()
        
        # Train models
        self.train_models()
        
        # Hyperparameter tuning
        self.hyperparameter_tuning()
        
        # Save models
        self.save_models()
        
        # Test inference on validation set
        self.test_inference_on_validation_set()
        
        print("\n" + "="*60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        # Example prediction
        print("\nExample prediction:")
        sample_data = {
            "Company": "Apple",
            "TypeName": "Ultrabook",
            "Inches": 13.3,
            "Ram": 8,
            "OpSys": "Mac",
            "Weight": 1.37,
            "Touchscreen": 0,
            "Ips": 1,
            "ppi": 226.0,
            "cpu Brand": "Intel Core i5",
            "HDD": 0,
            "SSD": 128,
            "Gpu Brand": "Intel"
        }
        
        predicted_price = self.predict_price(sample_data)
        if predicted_price:
            print(f"Predicted price for sample laptop: ${predicted_price:.2f}")


def main():
    """Main function to run the laptop price prediction pipeline."""
    # Initialize the predictor
    predictor = LaptopPricePredictor("../mlops_version/data/laptop_data_combined.csv")
    
    # Run the full pipeline
    predictor.run_full_pipeline()


if __name__ == "__main__":
    main()