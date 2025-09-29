#!/usr/bin/env python3
"""
Laptop Price Inference Script
============================

This script provides a clean inference interface for predicting laptop prices
using the trained model. It includes validation and error handling.
"""

import pickle
import pandas as pd
import numpy as np
import os
from typing import Dict, Optional, List, Tuple

class LaptopPriceInference:
    """
    A clean inference class for laptop price prediction.
    """
    
    def __init__(self, model_path: str = "model.pkl", 
                 preprocessor_path: str = "ct.pkl",
                 reference_data_path: str = "df.pkl",
                 data_splits_path: str = "data_splits.pkl"):
        """
        Initialize the inference system.
        
        Args:
            model_path: Path to the trained model
            preprocessor_path: Path to the column transformer
            reference_data_path: Path to the reference dataset
        """
        self.model_path = model_path
        self.preprocessor_path = preprocessor_path
        self.reference_data_path = reference_data_path
        self.data_splits_path = data_splits_path
        
        self.model = None
        self.preprocessor = None
        self.reference_data = None
        self.data_splits = None
        self.feature_columns = None
        
        # Load all components
        self._load_components()
    
    def _load_components(self):
        """Load the trained model, preprocessor, and reference data."""
        try:
            # Load model
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"✅ Model loaded from {self.model_path}")
            
            # Load preprocessor
            with open(self.preprocessor_path, 'rb') as f:
                self.preprocessor = pickle.load(f)
            print(f"✅ Preprocessor loaded from {self.preprocessor_path}")
            
            # Load reference data
            with open(self.reference_data_path, 'rb') as f:
                self.reference_data = pickle.load(f)
            print(f"✅ Reference data loaded from {self.reference_data_path}")
            
            # Get feature columns (exclude Price)
            self.feature_columns = [col for col in self.reference_data.columns if col != 'Price']
            print(f"✅ Feature columns identified: {self.feature_columns}")
            
            # Load data splits (optional)
            try:
                with open(self.data_splits_path, 'rb') as f:
                    self.data_splits = pickle.load(f)
                print(f"✅ Data splits loaded from {self.data_splits_path}")
            except FileNotFoundError:
                print(f"⚠️ Data splits not found at {self.data_splits_path} (optional)")
                self.data_splits = None
            
        except FileNotFoundError as e:
            print(f"❌ Error loading components: {e}")
            print("Please ensure the model files exist in the data/ directory")
            raise
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            raise
    
    def validate_input(self, laptop_specs: Dict) -> Tuple[bool, List[str]]:
        """
        Validate input laptop specifications.
        
        Args:
            laptop_specs: Dictionary containing laptop specifications
            
        Returns:
            Tuple of (is_valid, list_of_errors)
        """
        errors = []
        
        # Check required fields
        required_fields = self.feature_columns
        missing_fields = [field for field in required_fields if field not in laptop_specs]
        if missing_fields:
            errors.append(f"Missing required fields: {missing_fields}")
        
        # Check data types and ranges
        if 'Inches' in laptop_specs:
            if not isinstance(laptop_specs['Inches'], (int, float)) or laptop_specs['Inches'] <= 0:
                errors.append("Inches must be a positive number")
        
        if 'Ram' in laptop_specs:
            if not isinstance(laptop_specs['Ram'], int) or laptop_specs['Ram'] <= 0:
                errors.append("RAM must be a positive integer")
        
        if 'Weight' in laptop_specs:
            if not isinstance(laptop_specs['Weight'], (int, float)) or laptop_specs['Weight'] <= 0:
                errors.append("Weight must be a positive number")
        
        # Check categorical values
        if 'OpSys' in laptop_specs:
            valid_os = ['Mac', 'Others/No OS/Linux']
            if laptop_specs['OpSys'] not in valid_os:
                errors.append(f"OpSys must be one of: {valid_os}")
        
        if 'Company' in laptop_specs:
            valid_companies = self.reference_data['Company'].unique().tolist()
            if laptop_specs['Company'] not in valid_companies:
                errors.append(f"Company must be one of: {valid_companies}")
        
        if 'TypeName' in laptop_specs:
            valid_types = self.reference_data['TypeName'].unique().tolist()
            if laptop_specs['TypeName'] not in valid_types:
                errors.append(f"TypeName must be one of: {valid_types}")
        
        return len(errors) == 0, errors
    
    def predict_price(self, laptop_specs: Dict) -> Dict:
        """
        Predict laptop price from specifications.
        
        Args:
            laptop_specs: Dictionary containing laptop specifications
            
        Returns:
            Dictionary containing prediction results and metadata
        """
        # Validate input
        is_valid, errors = self.validate_input(laptop_specs)
        if not is_valid:
            return {
                'success': False,
                'errors': errors,
                'predicted_price': None
            }
        
        try:
            # Convert to DataFrame
            input_df = pd.DataFrame([laptop_specs])
            
            # Ensure all required columns are present
            for col in self.feature_columns:
                if col not in input_df.columns:
                    input_df[col] = 0  # Default value for missing columns
            
            # Reorder columns to match training data
            input_df = input_df[self.feature_columns]
            
            # Transform the data
            transformed_data = self.preprocessor.transform(input_df)
            
            # Make prediction
            log_prediction = self.model.predict(transformed_data)
            predicted_price = np.exp(log_prediction)[0]  # Convert from log scale
            
            return {
                'success': True,
                'predicted_price': round(predicted_price, 2),
                'confidence': 'High' if predicted_price > 0 else 'Low',
                'input_specs': laptop_specs,
                'errors': []
            }
            
        except Exception as e:
            return {
                'success': False,
                'errors': [f"Prediction error: {str(e)}"],
                'predicted_price': None
            }
    
    def batch_predict(self, laptop_specs_list: List[Dict]) -> List[Dict]:
        """
        Predict prices for multiple laptops.
        
        Args:
            laptop_specs_list: List of laptop specification dictionaries
            
        Returns:
            List of prediction result dictionaries
        """
        results = []
        for i, specs in enumerate(laptop_specs_list):
            print(f"Processing laptop {i+1}/{len(laptop_specs_list)}...")
            result = self.predict_price(specs)
            results.append(result)
        return results
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary containing model information
        """
        info = {
            'model_type': type(self.model).__name__,
            'feature_count': len(self.feature_columns),
            'feature_columns': self.feature_columns,
            'training_data_size': len(self.reference_data),
            'price_range': {
                'min': round(self.reference_data['Price'].min(), 2),
                'max': round(self.reference_data['Price'].max(), 2),
                'mean': round(self.reference_data['Price'].mean(), 2)
            }
        }
        
        # Add data splits info if available
        if self.data_splits:
            split_info = self.data_splits['split_info']
            info['data_splits'] = {
                'train_size': split_info['train_size'],
                'val_size': split_info['val_size'],
                'test_size': split_info['test_size'],
                'train_pct': split_info['train_pct'],
                'val_pct': split_info['val_pct'],
                'test_pct': split_info['test_pct']
            }
        
        return info


def main():
    """Main function to demonstrate inference usage."""
    print("="*60)
    print("LAPTOP PRICE INFERENCE SYSTEM")
    print("="*60)
    
    # Initialize inference system
    try:
        inference = LaptopPriceInference()
    except Exception as e:
        print(f"Failed to initialize inference system: {e}")
        return
    
    # Show model info
    model_info = inference.get_model_info()
    print(f"\nModel Information:")
    print(f"Model Type: {model_info['model_type']}")
    print(f"Features: {model_info['feature_count']}")
    print(f"Training Data Size: {model_info['training_data_size']} laptops")
    print(f"Price Range: ${model_info['price_range']['min']} - ${model_info['price_range']['max']}")
    
    # Test predictions
    print("\n" + "="*60)
    print("TESTING PREDICTIONS")
    print("="*60)
    
    test_laptops = [
        {
            "name": "Apple MacBook Pro",
            "specs": {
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
        },
        {
            "name": "Gaming Laptop",
            "specs": {
                "Company": "Razer",
                "TypeName": "Gaming",
                "Inches": 15.6,
                "Ram": 16,
                "OpSys": "Others/No OS/Linux",
                "Weight": 2.1,
                "Touchscreen": 0,
                "Ips": 1,
                "ppi": 141.0,
                "cpu Brand": "Intel Core i7",
                "HDD": 0,
                "SSD": 512,
                "Gpu Brand": "Nvidia"
            }
        },
        {
            "name": "Budget Laptop",
            "specs": {
                "Company": "HP",
                "TypeName": "Notebook",
                "Inches": 15.6,
                "Ram": 4,
                "OpSys": "Others/No OS/Linux",
                "Weight": 1.8,
                "Touchscreen": 0,
                "Ips": 0,
                "ppi": 100.0,
                "cpu Brand": "Intel Core i3",
                "HDD": 500,
                "SSD": 0,
                "Gpu Brand": "Intel"
            }
        }
    ]
    
    # Make predictions
    for laptop in test_laptops:
        print(f"\n{laptop['name']}:")
        result = inference.predict_price(laptop['specs'])
        
        if result['success']:
            print(f"✅ Predicted Price: ${result['predicted_price']}")
        else:
            print(f"❌ Prediction Failed: {result['errors']}")
    
    print("\n" + "="*60)
    print("INFERENCE SYSTEM READY!")
    print("="*60)


if __name__ == "__main__":
    main()
