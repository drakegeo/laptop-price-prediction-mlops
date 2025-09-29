"""
Model validation and evaluation pipeline.
"""

import mlflow
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from typing import Dict, Any, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

class ModelValidator:
    """Model validation and evaluation pipeline."""
    
    def __init__(self):
        self.validation_results = {}
    
    def validate_model(self, model, X_test: pd.DataFrame, y_test: pd.Series, 
                      model_name: str) -> Dict[str, Any]:
        """Validate model performance on test set."""
        
        with mlflow.start_run(run_name=f"{model_name}_validation"):
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            
            # Calculate percentage errors
            mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
            
            # Log metrics
            mlflow.log_metric("validation_r2", r2)
            mlflow.log_metric("validation_rmse", rmse)
            mlflow.log_metric("validation_mae", mae)
            mlflow.log_metric("validation_mape", mape)
            
            # Store results
            validation_results = {
                'model_name': model_name,
                'r2': r2,
                'rmse': rmse,
                'mae': mae,
                'mape': mape,
                'predictions': y_pred,
                'actual': y_test
            }
            
            self.validation_results[model_name] = validation_results
            
            print(f"Validation Results for {model_name}:")
            print(f"  R2 Score: {r2:.4f}")
            print(f"  RMSE: {rmse:.4f}")
            print(f"  MAE: {mae:.4f}")
            print(f"  MAPE: {mape:.2f}%")
            
            return validation_results
    
    def cross_validate_model(self, model, X: pd.DataFrame, y: pd.Series, 
                           cv_folds: int = 5) -> Dict[str, Any]:
        """Perform cross-validation on the model."""
        
        from sklearn.model_selection import cross_val_score
        
        # Perform cross-validation
        cv_scores = cross_val_score(model, X, y, cv=cv_folds, scoring='r2')
        
        cv_results = {
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'cv_folds': cv_folds
        }
        
        print(f"Cross-validation Results ({cv_folds} folds):")
        print(f"  Mean R2: {cv_results['cv_mean']:.4f} (+/- {cv_results['cv_std'] * 2:.4f})")
        
        return cv_results
    
    def generate_validation_report(self, output_dir: Path = None) -> str:
        """Generate a comprehensive validation report."""
        
        if output_dir is None:
            output_dir = Path("validation_reports")
        output_dir.mkdir(exist_ok=True)
        
        report_path = output_dir / "validation_report.txt"
        
        with open(report_path, 'w') as f:
            f.write("LAPTOP PRICE PREDICTION - MODEL VALIDATION REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            for model_name, results in self.validation_results.items():
                f.write(f"MODEL: {model_name}\n")
                f.write("-" * 30 + "\n")
                f.write(f"R2 Score: {results['r2']:.4f}\n")
                f.write(f"RMSE: {results['rmse']:.4f}\n")
                f.write(f"MAE: {results['mae']:.4f}\n")
                f.write(f"MAPE: {results['mape']:.2f}%\n")
                f.write("\n")
            
            # Find best model
            best_model = max(self.validation_results.items(), 
                           key=lambda x: x[1]['r2'])
            f.write(f"BEST MODEL: {best_model[0]}\n")
            f.write(f"Best R2 Score: {best_model[1]['r2']:.4f}\n")
        
        print(f"Validation report saved to {report_path}")
        return str(report_path)
    
    def plot_predictions(self, model_name: str, output_dir: Path = None):
        """Create prediction vs actual plots."""
        
        if output_dir is None:
            output_dir = Path("validation_plots")
        output_dir.mkdir(exist_ok=True)
        
        if model_name not in self.validation_results:
            print(f"No validation results found for {model_name}")
            return
        
        results = self.validation_results[model_name]
        y_actual = results['actual']
        y_pred = results['predictions']
        
        # Create plots
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Scatter plot: Predicted vs Actual
        axes[0].scatter(y_actual, y_pred, alpha=0.6)
        axes[0].plot([y_actual.min(), y_actual.max()], 
                    [y_actual.min(), y_actual.max()], 'r--', lw=2)
        axes[0].set_xlabel('Actual Price (log)')
        axes[0].set_ylabel('Predicted Price (log)')
        axes[0].set_title(f'{model_name} - Predicted vs Actual')
        axes[0].grid(True)
        
        # Residuals plot
        residuals = y_actual - y_pred
        axes[1].scatter(y_pred, residuals, alpha=0.6)
        axes[1].axhline(y=0, color='r', linestyle='--')
        axes[1].set_xlabel('Predicted Price (log)')
        axes[1].set_ylabel('Residuals')
        axes[1].set_title(f'{model_name} - Residuals Plot')
        axes[1].grid(True)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = output_dir / f"{model_name}_validation_plots.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Validation plots saved to {plot_path}")
    
    def evaluate_model_performance(self, model_name: str) -> Dict[str, str]:
        """Evaluate model performance and provide recommendations."""
        
        if model_name not in self.validation_results:
            return {"error": f"No validation results found for {model_name}"}
        
        results = self.validation_results[model_name]
        r2 = results['r2']
        mape = results['mape']
        
        performance = {}
        
        # R2 Score evaluation
        if r2 >= 0.9:
            performance['r2_rating'] = "Excellent"
        elif r2 >= 0.8:
            performance['r2_rating'] = "Good"
        elif r2 >= 0.7:
            performance['r2_rating'] = "Fair"
        else:
            performance['r2_rating'] = "Poor"
        
        # MAPE evaluation
        if mape <= 10:
            performance['mape_rating'] = "Excellent"
        elif mape <= 20:
            performance['mape_rating'] = "Good"
        elif mape <= 30:
            performance['mape_rating'] = "Fair"
        else:
            performance['mape_rating'] = "Poor"
        
        # Overall recommendation
        if r2 >= 0.8 and mape <= 20:
            performance['recommendation'] = "Model is ready for production"
        elif r2 >= 0.7 and mape <= 30:
            performance['recommendation'] = "Model needs improvement before production"
        else:
            performance['recommendation'] = "Model requires significant improvement"
        
        return performance
