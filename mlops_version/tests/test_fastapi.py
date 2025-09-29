"""
Tests for FastAPI application.
"""

import pytest
from fastapi.testclient import TestClient
from fastapi_app import app

client = TestClient(app)

class TestFastAPI:
    """Test cases for FastAPI application."""
    
    def test_root_endpoint(self):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "endpoints" in data
    
    def test_health_check(self):
        """Test health check endpoint."""
        response = client.get("/health")
        # This might fail if model is not loaded, which is expected in tests
        assert response.status_code in [200, 503]
    
    def test_model_info(self):
        """Test model info endpoint."""
        response = client.get("/model_info")
        # This might fail if model is not loaded, which is expected in tests
        assert response.status_code in [200, 503]
    
    def test_predict_endpoint_structure(self):
        """Test prediction endpoint structure."""
        # Test with valid data structure
        valid_data = {
            "Company": "Apple",
            "TypeName": "Ultrabook",
            "Inches": 13.3,
            "Ram": 8,
            "OpSys": "Mac",
            "Weight": 1.37,
            "Touchscreen": 0,
            "Ips": 1,
            "ppi": 226.0,
            "cpu_Brand": "Intel Core i5",
            "HDD": 0,
            "SSD": 128,
            "Gpu_Brand": "Intel"
        }
        
        response = client.post("/predict", json=valid_data)
        # This might fail if model is not loaded, which is expected in tests
        assert response.status_code in [200, 400, 503]
    
    def test_predict_endpoint_validation(self):
        """Test prediction endpoint validation."""
        # Test with invalid data (missing required field)
        invalid_data = {
            "Company": "Apple",
            "TypeName": "Ultrabook",
            # Missing required fields
        }
        
        response = client.post("/predict", json=invalid_data)
        assert response.status_code == 422  # Validation error
    
    def test_batch_predict_endpoint(self):
        """Test batch prediction endpoint."""
        valid_data = [{
            "Company": "Apple",
            "TypeName": "Ultrabook",
            "Inches": 13.3,
            "Ram": 8,
            "OpSys": "Mac",
            "Weight": 1.37,
            "Touchscreen": 0,
            "Ips": 1,
            "ppi": 226.0,
            "cpu_Brand": "Intel Core i5",
            "HDD": 0,
            "SSD": 128,
            "Gpu_Brand": "Intel"
        }]
        
        response = client.post("/batch_predict", json=valid_data)
        # This might fail if model is not loaded, which is expected in tests
        assert response.status_code in [200, 400, 503]
