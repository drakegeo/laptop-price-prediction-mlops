"""
FastAPI application for serving laptop price predictions.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import uvicorn
from config import MODELS_DIR, MODEL_NAME

# Initialize FastAPI app
app = FastAPI(
    title="Laptop Price Prediction API",
    description="API for predicting laptop prices using machine learning",
    version="1.0.0"
)

# Global variables for model and processor
model = None
processor = None

class LaptopSpecs(BaseModel):
    """Pydantic model for laptop specifications input."""
    Company: str = Field(..., description="Laptop manufacturer")
    TypeName: str = Field(..., description="Laptop type (Ultrabook, Gaming, etc.)")
    Inches: float = Field(..., ge=10, le=20, description="Screen size in inches")
    Ram: int = Field(..., ge=1, le=64, description="RAM in GB")
    OpSys: str = Field(..., description="Operating System")
    Weight: float = Field(..., ge=0.5, le=5.0, description="Weight in kg")
    Touchscreen: int = Field(..., ge=0, le=1, description="Touchscreen (0 or 1)")
    Ips: int = Field(..., ge=0, le=1, description="IPS display (0 or 1)")
    ppi: float = Field(..., ge=50, le=500, description="Pixels per inch")
    cpu_Brand: str = Field(..., description="CPU brand")
    HDD: int = Field(..., ge=0, le=2000, description="HDD storage in GB")
    SSD: int = Field(..., ge=0, le=2000, description="SSD storage in GB")
    Gpu_Brand: str = Field(..., description="GPU brand")

class PredictionResponse(BaseModel):
    """Pydantic model for prediction response."""
    predicted_price: float = Field(..., description="Predicted price in USD")
    confidence: str = Field(..., description="Confidence level")
    model_info: Dict[str, Any] = Field(..., description="Model information")

@app.on_event("startup")
async def load_model():
    """Load the trained model and processor on startup."""
    global model, processor
    
    try:
        model_path = MODELS_DIR / f"{MODEL_NAME}.joblib"
        processor_path = MODELS_DIR / f"{MODEL_NAME}_processor.joblib"
        
        if not model_path.exists() or not processor_path.exists():
            raise FileNotFoundError("Model or processor files not found")
        
        model = joblib.load(model_path)
        processor = joblib.load(processor_path)
        
        print(f"Model loaded successfully from {model_path}")
        print(f"Processor loaded successfully from {processor_path}")
        
    except Exception as e:
        print(f"Error loading model: {e}")
        raise

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Laptop Price Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "model_info": "/model_info"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {"status": "healthy", "model_loaded": True}

@app.get("/model_info")
async def model_info():
    """Get information about the loaded model."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": type(model).__name__,
        "model_name": MODEL_NAME,
        "features": processor.feature_columns if hasattr(processor, 'feature_columns') else "Unknown"
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_price(laptop_specs: LaptopSpecs):
    """Predict laptop price based on specifications."""
    
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert input to DataFrame and map column names
        input_dict = laptop_specs.dict()
        
        # Map underscore field names to space field names that the model expects
        input_dict["cpu Brand"] = input_dict.pop("cpu_Brand")
        input_dict["Gpu Brand"] = input_dict.pop("Gpu_Brand")
        
        # Map CPU brand to training categories
        cpu_brand = input_dict["cpu Brand"]
        if cpu_brand in ["Intel Core i5", "Intel Core i7", "Intel Core i3"]:
            input_dict["cpu Brand"] = cpu_brand
        elif cpu_brand.startswith("Intel"):
            input_dict["cpu Brand"] = "Other Intel Processor"
        elif cpu_brand.startswith("AMD"):
            input_dict["cpu Brand"] = "AMD Processor"
        else:
            input_dict["cpu Brand"] = "Other Intel Processor"  # Default fallback
        
        # Map GPU brand (just use the first word, as in training)
        gpu_brand = input_dict["Gpu Brand"]
        input_dict["Gpu Brand"] = gpu_brand.split()[0] if gpu_brand else "Intel"
        
        input_data = pd.DataFrame([input_dict])
        
        # Process the data using the processor
        X_processed = processor.column_transformer.transform(input_data)
        
        # Scale the features if scaler is available
        if hasattr(processor, 'scaler') and processor.scaler is not None:
            X_scaled = processor.scaler.transform(X_processed)
        else:
            X_scaled = X_processed
        
        # Make prediction
        log_prediction = model.predict(X_scaled)
        predicted_price = np.exp(log_prediction)[0]  # Convert from log scale
        
        # Determine confidence level based on prediction range
        if 1000 <= predicted_price <= 50000:
            confidence = "High"
        elif 500 <= predicted_price < 1000 or 50000 < predicted_price <= 100000:
            confidence = "Medium"
        else:
            confidence = "Low"
        
        return PredictionResponse(
            predicted_price=round(predicted_price, 2),
            confidence=confidence,
            model_info={
                "model_type": type(model).__name__,
                "input_specs": laptop_specs.dict()
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")

@app.post("/batch_predict")
async def batch_predict(laptop_specs_list: list[LaptopSpecs]):
    """Predict prices for multiple laptops."""
    
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        results = []
        
        for i, specs in enumerate(laptop_specs_list):
            try:
                # Convert input to DataFrame
                input_data = pd.DataFrame([specs.dict()])
                
                # Process the data
                X_processed = processor.column_transformer.transform(input_data)
                
                # Scale the features if scaler is available
                if hasattr(processor, 'scaler') and processor.scaler is not None:
                    X_scaled = processor.scaler.transform(X_processed)
                else:
                    X_scaled = X_processed
                
                # Make prediction
                log_prediction = model.predict(X_scaled)
                predicted_price = np.exp(log_prediction)[0]
                
                results.append({
                    "index": i,
                    "predicted_price": round(predicted_price, 2),
                    "success": True
                })
                
            except Exception as e:
                results.append({
                    "index": i,
                    "error": str(e),
                    "success": False
                })
        
        return {
            "total_predictions": len(laptop_specs_list),
            "successful_predictions": sum(1 for r in results if r["success"]),
            "results": results
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Batch prediction failed: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(
        "fastapi_app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
