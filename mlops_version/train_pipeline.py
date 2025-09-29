"""
Complete training pipeline that orchestrates the MLOps workflow.
"""

import mlflow
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import os
import shutil
from typing import Dict, Any

from config import MLFLOW_TRACKING_URI, MLFLOW_DEFAULT_ARTIFACT_ROOT, TRAIN_DATA_PATH, MODELS_DIR, MODEL_NAME
from data_processing import LaptopDataProcessor
from model_training import ModelTrainer
from model_validation import ModelValidator

def cleanup_mlflow_data():
    """Clean up corrupted MLflow data to prevent migration errors."""
    print("🧹 Cleaning up MLflow data...")
    
    # Remove corrupted database
    if os.path.exists("mlflow.db"):
        try:
            os.remove("mlflow.db")
            print("✅ Removed corrupted mlflow.db")
        except Exception as e:
            print(f"⚠️  Could not remove mlflow.db: {e}")
    
    # Remove corrupted mlruns directory
    if os.path.exists("mlruns"):
        try:
            shutil.rmtree("mlruns")
            print("✅ Removed corrupted mlruns directory")
        except Exception as e:
            print(f"⚠️  Could not remove mlruns directory: {e}")
    
    print("✅ MLflow cleanup completed")

# Set MLflow tracking URI
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("laptop_price_prediction")

def main():
    """Main training pipeline."""
    
    print("=" * 60)
    print("LAPTOP PRICE PREDICTION - MLOPS TRAINING PIPELINE")
    print("=" * 60)
    
    # Step 0: Cleanup MLflow data (prevent migration errors)
    print("\n0. MLFLOW CLEANUP")
    print("-" * 30)
    cleanup_mlflow_data()
    
    # Step 1: Data Processing
    print("\n1. DATA PROCESSING")
    print("-" * 30)
    
    # Load data
    print("Loading data...")
    df = pd.read_csv(TRAIN_DATA_PATH)
    print(f"Data loaded: {df.shape}")
    
    # Initialize processor
    processor = LaptopDataProcessor()
    
    # Clean data
    df_clean = processor.clean_data(df)
    
    # Validate data
    if not processor.validate_data(df_clean):
        print("Data validation failed!")
        return
    
    print("Data validation passed!")
    
    # Prepare features
    X, y = processor.prepare_features(df_clean)
    print(f"Features prepared: {X.shape}")
    
    # Split data
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled = processor.split_data(X, y)
    print(f"Data split - Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
    
    # Step 2: Model Training
    print("\n2. MODEL TRAINING")
    print("-" * 30)
    
    trainer = ModelTrainer()
    
    # Train models
    training_results = trainer.train_models(
        X_train, y_train, X_test, y_test, X_train_scaled, X_test_scaled
    )
    
    # Hyperparameter tuning
    tuning_results = trainer.hyperparameter_tuning(X_train, y_train, X_test, y_test)
    
    print(f"Best model: {trainer.best_model_name} with R2: {trainer.best_score:.4f}")
    
    # Step 3: Model Validation
    print("\n3. MODEL VALIDATION")
    print("-" * 30)
    
    validator = ModelValidator()
    
    # Validate the best model
    validation_results = validator.validate_model(
        trainer.best_model, X_test, y_test, trainer.best_model_name
    )
    
    # Cross-validation
    cv_results = validator.cross_validate_model(trainer.best_model, X_train, y_train)
    
    # Generate validation report
    report_path = validator.generate_validation_report()
    
    # Create validation plots
    validator.plot_predictions(trainer.best_model_name)
    
    # Step 4: Model Packaging
    print("\n4. MODEL PACKAGING")
    print("-" * 30)
    
    # Save the best model and processor
    model_path, processor_path = trainer.save_model(
        trainer.best_model, MODEL_NAME, processor
    )
    
    # Log model artifacts with MLflow
    with mlflow.start_run(run_name="model_packaging"):
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(processor_path))
        mlflow.log_artifact(report_path)
        
        # Log model metadata
        mlflow.log_param("model_name", MODEL_NAME)
        mlflow.log_param("model_type", type(trainer.best_model).__name__)
        mlflow.log_metric("best_r2_score", trainer.best_score)
        mlflow.log_metric("validation_r2", validation_results['r2'])
        mlflow.log_metric("validation_rmse", validation_results['rmse'])
        mlflow.log_metric("validation_mae", validation_results['mae'])
        mlflow.log_metric("validation_mape", validation_results['mape'])
        
        # Log the model
        if trainer.best_model_name in ['LinearRegression', 'KNeighborsRegressor', 'SVR']:
            mlflow.sklearn.log_model(trainer.best_model, "production_model")
        else:
            mlflow.xgboost.log_model(trainer.best_model, "production_model")
    
    print("Model packaged and logged to MLflow!")
    
    # Step 5: Pipeline Summary
    print("\n5. PIPELINE SUMMARY")
    print("-" * 30)
    
    print(f"✅ Data processed: {df_clean.shape[0]} samples")
    print(f"✅ Models trained: {len(training_results)} models")
    print(f"✅ Best model: {trainer.best_model_name}")
    print(f"✅ Best R2 score: {trainer.best_score:.4f}")
    print(f"✅ Validation R2: {validation_results['r2']:.4f}")
    print(f"✅ Model saved: {model_path}")
    print(f"✅ Processor saved: {processor_path}")
    print(f"✅ Validation report: {report_path}")
    
    print("\n" + "=" * 60)
    print("MLOPS TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    
    return {
        'best_model': trainer.best_model,
        'best_model_name': trainer.best_model_name,
        'best_score': trainer.best_score,
        'validation_results': validation_results,
        'model_path': model_path,
        'processor_path': processor_path
    }

if __name__ == "__main__":
    main()
