"""
Model training pipeline with MLflow integration.
"""

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import AdaBoostRegressor
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from xgboost import XGBRegressor
import joblib
from typing import Dict, Any, Tuple
import os
from config import MLFLOW_TRACKING_URI, MLFLOW_DEFAULT_ARTIFACT_ROOT, MODELS_DIR

# Set MLflow tracking URI
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("laptop_price_prediction")

class ModelTrainer:
    """Model training pipeline with MLflow integration."""
    
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_score = 0
        
    def train_models(self, X_train: pd.DataFrame, y_train: pd.Series, 
                    X_test: pd.DataFrame, y_test: pd.Series,
                    X_train_scaled: np.ndarray, X_test_scaled: np.ndarray) -> Dict[str, Any]:
        """Train multiple models and log results with MLflow."""
        
        with mlflow.start_run(run_name="laptop_price_training"):
            # Log parameters
            mlflow.log_param("train_size", len(X_train))
            mlflow.log_param("test_size", len(X_test))
            mlflow.log_param("features", X_train.shape[1])
            
            # Initialize models
            models = {
                'LinearRegression': LinearRegression(),
                'KNeighborsRegressor': KNeighborsRegressor(),
                'DecisionTreeRegressor': DecisionTreeRegressor(),
                'RandomForestRegressor': RandomForestRegressor(random_state=42),
                'SVR': SVR(),
                'GradientBoostingRegressor': GradientBoostingRegressor(random_state=42),
                'AdaBoostRegressor': AdaBoostRegressor(random_state=42),
                'XGBRegressor': XGBRegressor(random_state=42)
            }
            
            results = {}
            
            for name, model in models.items():
                print(f"Training {name}...")
                
                with mlflow.start_run(nested=True, run_name=f"{name}_training"):
                    # Choose data based on model requirements
                    if name in ['LinearRegression', 'KNeighborsRegressor', 'SVR']:
                        X_train_use = X_train_scaled
                        X_test_use = X_test_scaled
                    else:
                        X_train_use = X_train
                        X_test_use = X_test
                    
                    # Train model
                    model.fit(X_train_use, y_train)
                    
                    # Make predictions
                    y_train_pred = model.predict(X_train_use)
                    y_test_pred = model.predict(X_test_use)
                    
                    # Calculate metrics
                    train_r2 = r2_score(y_train, y_train_pred)
                    test_r2 = r2_score(y_test, y_test_pred)
                    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
                    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
                    train_mae = mean_absolute_error(y_train, y_train_pred)
                    test_mae = mean_absolute_error(y_test, y_test_pred)
                    
                    # Log metrics
                    mlflow.log_metric("train_r2", train_r2)
                    mlflow.log_metric("test_r2", test_r2)
                    mlflow.log_metric("train_rmse", train_rmse)
                    mlflow.log_metric("test_rmse", test_rmse)
                    mlflow.log_metric("train_mae", train_mae)
                    mlflow.log_metric("test_mae", test_mae)
                    
                    # Log model
                    mlflow.sklearn.log_model(model, f"{name.lower()}_model")
                    
                    # Store results
                    results[name] = {
                        'model': model,
                        'train_r2': train_r2,
                        'test_r2': test_r2,
                        'train_rmse': train_rmse,
                        'test_rmse': test_rmse,
                        'train_mae': train_mae,
                        'test_mae': test_mae
                    }
                    
                    # Update best model
                    if test_r2 > self.best_score:
                        self.best_score = test_r2
                        self.best_model = model
                        self.best_model_name = name
                    
                    print(f"{name} - Train R2: {train_r2:.4f}, Test R2: {test_r2:.4f}")
            
            # Log best model
            mlflow.log_param("best_model", self.best_model_name)
            mlflow.log_metric("best_test_r2", self.best_score)
            
            # Log the best model
            if self.best_model_name in ['LinearRegression', 'KNeighborsRegressor', 'SVR']:
                mlflow.sklearn.log_model(self.best_model, "best_model")
            else:
                mlflow.xgboost.log_model(self.best_model, "best_model")
            
            return results
    
    def hyperparameter_tuning(self, X_train: pd.DataFrame, y_train: pd.Series,
                             X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """Perform hyperparameter tuning for the best models."""
        
        with mlflow.start_run(run_name="hyperparameter_tuning"):
            # XGBoost hyperparameter tuning
            print("Tuning XGBoost...")
            xgb_param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 4, 5, 6],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0]
            }
            
            xgb_model = XGBRegressor(random_state=42)
            xgb_search = RandomizedSearchCV(
                xgb_model, xgb_param_grid, n_iter=20, cv=5, 
                scoring='r2', random_state=42, n_jobs=1
            )
            
            xgb_search.fit(X_train, y_train)
            
            # Evaluate tuned model
            y_pred = xgb_search.predict(X_test)
            tuned_r2 = r2_score(y_test, y_pred)
            tuned_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            # Log tuned model results
            mlflow.log_params(xgb_search.best_params_)
            mlflow.log_metric("tuned_r2", tuned_r2)
            mlflow.log_metric("tuned_rmse", tuned_rmse)
            
            # Log the tuned model
            mlflow.xgboost.log_model(xgb_search.best_estimator_, "tuned_xgboost_model")
            
            print(f"Tuned XGBoost - R2: {tuned_r2:.4f}, RMSE: {tuned_rmse:.4f}")
            
            # Update best model if tuned version is better
            if tuned_r2 > self.best_score:
                self.best_model = xgb_search.best_estimator_
                self.best_model_name = "TunedXGBoost"
                self.best_score = tuned_r2
                print("Tuned XGBoost is the new best model!")
            
            return {
                'tuned_model': xgb_search.best_estimator_,
                'best_params': xgb_search.best_params_,
                'tuned_r2': tuned_r2,
                'tuned_rmse': tuned_rmse
            }
    
    def save_model(self, model, model_name: str, processor):
        """Save the trained model and preprocessor."""
        model_path = MODELS_DIR / f"{model_name}.joblib"
        processor_path = MODELS_DIR / f"{model_name}_processor.joblib"
        
        # Save model
        joblib.dump(model, model_path)
        
        # Save processor
        joblib.dump(processor, processor_path)
        
        print(f"Model saved to {model_path}")
        print(f"Processor saved to {processor_path}")
        
        return model_path, processor_path
