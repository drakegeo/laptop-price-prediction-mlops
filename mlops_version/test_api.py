#!/usr/bin/env python3
"""
Standalone API Testing Script for Laptop Price Prediction API

This script tests the FastAPI service with various laptop configurations
and provides detailed output about predictions and performance.

Usage:
    python test_api.py
"""

import requests
import json
import time
from typing import Dict, List, Any
import sys

# API Configuration
API_BASE_URL = "http://localhost:8000"
PREDICT_ENDPOINT = f"{API_BASE_URL}/predict"
BATCH_PREDICT_ENDPOINT = f"{API_BASE_URL}/batch_predict"
HEALTH_ENDPOINT = f"{API_BASE_URL}/health"
MODEL_INFO_ENDPOINT = f"{API_BASE_URL}/model_info"

# Test laptop configurations
TEST_LAPTOPS = [
    {
        "name": "Apple MacBook Pro 13\"",
        "specs": {
            "Company": "Apple",
            "TypeName": "Ultrabook",
            "Inches": 13.3,
            "Ram": 8,
            "OpSys": "Mac",
            "Weight": 1.37,
            "Touchscreen": 0,
            "Ips": 1,
            "ppi": 226.98,
            "cpu_Brand": "Intel",
            "HDD": 0,
            "SSD": 128,
            "Gpu_Brand": "Intel"
        }
    },
    {
        "name": "Gaming Laptop",
        "specs": {
            "Company": "Dell",
            "TypeName": "Gaming",
            "Inches": 15.6,
            "Ram": 16,
            "OpSys": "Others/No OS/Linux",
            "Weight": 2.5,
            "Touchscreen": 0,
            "Ips": 1,
            "ppi": 141.21,
            "cpu_Brand": "Intel Core i7",
            "HDD": 1000,
            "SSD": 256,
            "Gpu_Brand": "Nvidia"
        }
    },
    {
        "name": "Budget Laptop",
        "specs": {
            "Company": "HP",
            "TypeName": "Notebook",
            "Inches": 14.0,
            "Ram": 4,
            "OpSys": "Others/No OS/Linux",
            "Weight": 1.8,
            "Touchscreen": 0,
            "Ips": 0,
            "ppi": 157.35,
            "cpu_Brand": "AMD",
            "HDD": 500,
            "SSD": 0,
            "Gpu_Brand": "AMD"
        }
    },
    {
        "name": "High-End Workstation",
        "specs": {
            "Company": "Lenovo",
            "TypeName": "Workstation",
            "Inches": 17.3,
            "Ram": 32,
            "OpSys": "Others/No OS/Linux",
            "Weight": 3.2,
            "Touchscreen": 1,
            "Ips": 1,
            "ppi": 127.34,
            "cpu_Brand": "Intel Core i7",
            "HDD": 2000,
            "SSD": 512,
            "Gpu_Brand": "Nvidia"
        }
    },
    {
        "name": "2-in-1 Convertible",
        "specs": {
            "Company": "Microsoft",
            "TypeName": "2 in 1 Convertible",
            "Inches": 13.5,
            "Ram": 8,
            "OpSys": "Others/No OS/Linux",
            "Weight": 1.2,
            "Touchscreen": 1,
            "Ips": 1,
            "ppi": 267.0,
            "cpu_Brand": "Intel Core i5",
            "HDD": 0,
            "SSD": 256,
            "Gpu_Brand": "Intel"
        }
    }
]

def test_api_health() -> bool:
    """Test if the API is running and healthy."""
    try:
        response = requests.get(HEALTH_ENDPOINT, timeout=5)
        if response.status_code == 200:
            print("✅ API Health Check: PASSED")
            return True
        else:
            print(f"❌ API Health Check: FAILED (Status: {response.status_code})")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ API Health Check: FAILED (Error: {e})")
        return False

def get_model_info() -> Dict[str, Any]:
    """Get model information from the API."""
    try:
        response = requests.get(MODEL_INFO_ENDPOINT, timeout=5)
        if response.status_code == 200:
            return response.json()
        else:
            print(f"⚠️  Could not get model info (Status: {response.status_code})")
            return {}
    except requests.exceptions.RequestException as e:
        print(f"⚠️  Could not get model info (Error: {e})")
        return {}

def test_single_prediction(laptop: Dict[str, Any]) -> Dict[str, Any]:
    """Test a single laptop prediction."""
    try:
        start_time = time.time()
        response = requests.post(PREDICT_ENDPOINT, json=laptop["specs"], timeout=10)
        end_time = time.time()
        
        result = {
            "name": laptop["name"],
            "status_code": response.status_code,
            "response_time": round((end_time - start_time) * 1000, 2),  # ms
            "success": response.status_code == 200
        }
        
        if response.status_code == 200:
            data = response.json()
            result.update({
                "predicted_price": data.get("predicted_price", 0),
                "confidence": data.get("confidence", "Unknown"),
                "model_info": data.get("model_info", {})
            })
        else:
            result["error"] = response.text
            
        return result
        
    except requests.exceptions.RequestException as e:
        return {
            "name": laptop["name"],
            "success": False,
            "error": str(e),
            "response_time": 0
        }

def test_batch_prediction(laptops: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Test batch prediction with multiple laptops."""
    try:
        specs_list = [laptop["specs"] for laptop in laptops]
        start_time = time.time()
        response = requests.post(BATCH_PREDICT_ENDPOINT, json=specs_list, timeout=30)
        end_time = time.time()
        
        result = {
            "status_code": response.status_code,
            "response_time": round((end_time - start_time) * 1000, 2),  # ms
            "success": response.status_code == 200,
            "count": len(laptops)
        }
        
        if response.status_code == 200:
            data = response.json()
            result["predictions"] = data
        else:
            result["error"] = response.text
            
        return result
        
    except requests.exceptions.RequestException as e:
        return {
            "success": False,
            "error": str(e),
            "response_time": 0,
            "count": len(laptops)
        }

def print_prediction_result(result: Dict[str, Any]):
    """Print formatted prediction result."""
    print(f"\n{'='*60}")
    print(f"Laptop: {result['name']}")
    print(f"{'='*60}")
    
    if result["success"]:
        print(f"✅ Prediction: ${result['predicted_price']:,.2f}")
        print(f"🎯 Confidence: {result['confidence']}")
        print(f"⏱️  Response Time: {result['response_time']} ms")
        
        if "model_info" in result and result["model_info"]:
            model_info = result["model_info"]
            print(f"🤖 Model: {model_info.get('model_type', 'Unknown')}")
    else:
        print(f"❌ Prediction Failed")
        print(f"📊 Status Code: {result.get('status_code', 'Unknown')}")
        print(f"⏱️  Response Time: {result['response_time']} ms")
        if "error" in result:
            print(f"🚨 Error: {result['error']}")

def print_batch_result(result: Dict[str, Any]):
    """Print formatted batch prediction result."""
    print(f"\n{'='*60}")
    print(f"Batch Prediction Results")
    print(f"{'='*60}")
    
    if result["success"]:
        print(f"✅ Batch Prediction: SUCCESS")
        print(f"📊 Count: {result['count']} laptops")
        print(f"⏱️  Total Response Time: {result['response_time']} ms")
        print(f"⚡ Average Time per Prediction: {result['response_time']/result['count']:.2f} ms")
        
        if "predictions" in result:
            print(f"\n📋 Individual Predictions:")
            for i, pred in enumerate(result["predictions"], 1):
                if isinstance(pred, dict) and "predicted_price" in pred:
                    print(f"  {i}. ${pred['predicted_price']:,.2f} (Confidence: {pred.get('confidence', 'Unknown')})")
    else:
        print(f"❌ Batch Prediction Failed")
        print(f"📊 Status Code: {result.get('status_code', 'Unknown')}")
        print(f"⏱️  Response Time: {result['response_time']} ms")
        if "error" in result:
            print(f"🚨 Error: {result['error']}")

def main():
    """Main testing function."""
    print("🚀 Starting Laptop Price Prediction API Tests")
    print("=" * 60)
    
    # Test API health
    if not test_api_health():
        print("\n❌ API is not running. Please start the FastAPI service first:")
        print("   cd mlops_version")
        print("   uvicorn fastapi_app:app --host 0.0.0.0 --port 8000 --reload")
        sys.exit(1)
    
    # Get model info
    print("\n📊 Model Information:")
    model_info = get_model_info()
    if model_info:
        print(f"   Model Type: {model_info.get('model_type', 'Unknown')}")
        print(f"   Model Name: {model_info.get('model_name', 'Unknown')}")
        print(f"   Features: {len(model_info.get('features', []))} features")
    
    # Test single predictions
    print(f"\n🔍 Testing Single Predictions ({len(TEST_LAPTOPS)} laptops)")
    print("-" * 60)
    
    single_results = []
    for laptop in TEST_LAPTOPS:
        result = test_single_prediction(laptop)
        single_results.append(result)
        print_prediction_result(result)
    
    # Test batch prediction
    print(f"\n📦 Testing Batch Prediction ({len(TEST_LAPTOPS)} laptops)")
    print("-" * 60)
    
    batch_result = test_batch_prediction(TEST_LAPTOPS)
    print_batch_result(batch_result)
    
    # Summary
    print(f"\n📈 Test Summary")
    print("=" * 60)
    
    successful_single = sum(1 for r in single_results if r["success"])
    total_single = len(single_results)
    
    print(f"Single Predictions: {successful_single}/{total_single} successful")
    print(f"Batch Prediction: {'✅ SUCCESS' if batch_result['success'] else '❌ FAILED'}")
    
    if successful_single > 0:
        avg_response_time = sum(r["response_time"] for r in single_results if r["success"]) / successful_single
        print(f"Average Response Time: {avg_response_time:.2f} ms")
    
    print(f"\n🎉 API Testing Complete!")
    
    # Return appropriate exit code
    if successful_single == total_single and batch_result["success"]:
        sys.exit(0)  # All tests passed
    else:
        sys.exit(1)  # Some tests failed

if __name__ == "__main__":
    main()
