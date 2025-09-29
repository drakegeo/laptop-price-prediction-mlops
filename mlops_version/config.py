"""
Configuration settings for the MLOps pipeline.
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"

# MLflow configuration
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_DEFAULT_ARTIFACT_ROOT = str(MLRUNS_DIR)

# FastAPI configuration
API_HOST = "0.0.0.0"
API_PORT = 8000
API_WORKERS = 1

# Model configuration
MODEL_NAME = "laptop_price_predictor"
MODEL_VERSION = "latest"

# Data configuration
TRAIN_DATA_PATH = DATA_DIR / "laptop_data_combined.csv"
TEST_DATA_PATH = DATA_DIR / "test_data.csv"

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, MLRUNS_DIR]:
    directory.mkdir(exist_ok=True)
