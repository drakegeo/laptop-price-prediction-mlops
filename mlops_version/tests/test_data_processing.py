"""
Tests for data processing pipeline.
"""

import pytest
import pandas as pd
import numpy as np
from data_processing import LaptopDataProcessor

class TestLaptopDataProcessor:
    """Test cases for LaptopDataProcessor."""
    
    def setup_method(self):
        """Set up test data."""
        self.processor = LaptopDataProcessor()
        
        # Create sample data
        self.sample_data = pd.DataFrame({
            'Manufacturer': ['Apple', 'HP', 'Dell'],
            'Category': ['Ultrabook', 'Notebook', 'Gaming'],
            'Screen Size': ['13.3"', '15.6"', '17.3"'],
            'Screen': ['2560x1600', '1920x1080', '1920x1080'],
            'CPU': ['Intel Core i5', 'Intel Core i7', 'AMD Ryzen 7'],
            'RAM': ['8GB', '16GB', '32GB'],
            ' Storage': ['256GB SSD', '512GB SSD', '1TB HDD + 256GB SSD'],
            'GPU': ['Intel Iris Xe', 'NVIDIA GTX 1650', 'NVIDIA RTX 3070'],
            'Operating System': ['macOS', 'Windows 10', 'Windows 10'],
            'Weight': ['1.37kg', '2.1kg', '2.8kg'],
            'Price': [1500000, 1200000, 2000000]
        })
    
    def test_clean_data(self):
        """Test data cleaning functionality."""
        cleaned_data = self.processor.clean_data(self.sample_data)
        
        # Check that data is cleaned
        assert 'Company' in cleaned_data.columns
        assert 'TypeName' in cleaned_data.columns
        assert 'Inches' in cleaned_data.columns
        assert 'Ram' in cleaned_data.columns
        assert 'Weight' in cleaned_data.columns
        assert 'Price' in cleaned_data.columns
        
        # Check data types
        assert cleaned_data['Inches'].dtype == 'float64'
        assert cleaned_data['Ram'].dtype == 'int64'
        assert cleaned_data['Weight'].dtype == 'float64'
        
        # Check that prices are scaled down
        assert cleaned_data['Price'].max() < 10000  # Should be much smaller than original
    
    def test_extract_features(self):
        """Test feature extraction."""
        cleaned_data = self.processor.clean_data(self.sample_data)
        
        # Check that new features are created
        assert 'Touchscreen' in cleaned_data.columns
        assert 'Ips' in cleaned_data.columns
        assert 'ppi' in cleaned_data.columns
        assert 'cpu Brand' in cleaned_data.columns
        assert 'HDD' in cleaned_data.columns
        assert 'SSD' in cleaned_data.columns
        assert 'Gpu Brand' in cleaned_data.columns
        
        # Check feature values
        assert cleaned_data['Touchscreen'].isin([0, 1]).all()
        assert cleaned_data['Ips'].isin([0, 1]).all()
        assert cleaned_data['ppi'].dtype == 'float64'
        assert cleaned_data['HDD'].dtype == 'int64'
        assert cleaned_data['SSD'].dtype == 'int64'
    
    def test_prepare_features(self):
        """Test feature preparation for modeling."""
        cleaned_data = self.processor.clean_data(self.sample_data)
        X, y = self.processor.prepare_features(cleaned_data)
        
        # Check that features and target are separated
        assert 'Price' not in X.columns
        assert len(y) == len(X)
        
        # Check that target is log-transformed
        assert y.dtype == 'float64'
        assert y.min() > 0  # Log of positive numbers should be positive
    
    def test_split_data(self):
        """Test data splitting functionality."""
        cleaned_data = self.processor.clean_data(self.sample_data)
        X, y = self.processor.prepare_features(cleaned_data)
        
        X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled = self.processor.split_data(X, y)
        
        # Check that data is split correctly
        assert len(X_train) + len(X_test) == len(X)
        assert len(y_train) + len(y_test) == len(y)
        
        # Check that scaled data has the same shape
        assert X_train_scaled.shape == X_train.shape
        assert X_test_scaled.shape == X_test.shape
    
    def test_validate_data(self):
        """Test data validation."""
        cleaned_data = self.processor.clean_data(self.sample_data)
        
        # This should pass validation
        assert self.processor.validate_data(cleaned_data) == True
        
        # Test with invalid data
        invalid_data = cleaned_data.copy()
        invalid_data.loc[0, 'Company'] = 'InvalidBrand'
        
        # This should fail validation
        assert self.processor.validate_data(invalid_data) == False
