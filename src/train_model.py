import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import joblib
import os
from data_loader import load_california_data
from preprocess import preprocess_data
from feature_engineering import engineer_features
from evaluate import evaluate_model
from mlflow_utils import get_logger
from visualization import plot_feature_importance, plot_model_comparison

def get_models():
    """
    Returns a dictionary of regression models to be trained.
    """
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42)
    }

def train_selected_models(X_train, y_train, X_test, y_test, logger=None):
    """
    Trains multiple models and returns a dictionary of fitted models and their metrics.
    Logs each model to MLflow if logger is provided.
    """
    models = get_models()
    trained_models = {}
    performance_results = {}

    print("\n--- Training and Comparing Models ---")
    print(f"{'Model Name':<20} | {'RMSE':<10} | {'R2 Score':<10}")
    print("-" * 46)
    
    for name, model in models.items():
        if logger:
            with logger.start_run(run_name=name):
                model.fit(X_train, y_train)
                metrics = evaluate_model(model, X_test, y_test)
                
                # Log to MLflow
                logger.log_params(model.get_params())
                logger.log_metrics(metrics)
                logger.log_model(model)
        else:
            model.fit(X_train, y_train)
            metrics = evaluate_model(model, X_test, y_test)
        
        trained_models[name] = model
        performance_results[name] = metrics
        
        print(f"{name:<20} | {metrics['rmse']:<10.4f} | {metrics['r2']:<10.4f}")
        
    return trained_models, performance_results

def train():
    """
    Master training function: loads data, processes, comparison-trains, and saves the winner.
    """
    # Define paths
    model_path = os.path.join("models", "model.pkl")
    scaler_path = os.path.join("models", "scaler.pkl")
    meta_path = os.path.join("models", "metadata.pkl")
    
    if not os.path.exists("models"):
        os.makedirs("models", exist_ok=True)

    # 1. Load and Prepare Data
    df = load_california_data()
    df = engineer_features(df)
    
    # 2. Extract Metadata (Means)
    feature_means = df.drop(columns=['MedHouseVal']).mean().to_dict()
    
    # 3. Preprocess
    print(f"Features before preprocessing: {df.drop(columns=['MedHouseVal']).columns.tolist()}")
    X_processed, y, scaler = preprocess_data(df, target_column='MedHouseVal')
    print(f"X_processed features count: {X_processed.shape[1]}")
    
    # 4. Split
    X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)
    
    # 5. Train & Select Best
    logger = get_logger("California_Housing_Pipeline")
    trained_models, results = train_selected_models(X_train, y_train, X_test, y_test, logger=logger)
    
    # Extract RMSE for comparison
    rmse_results = {name: metrics['rmse'] for name, metrics in results.items()}
    
    best_model_name = min(results, key=lambda x: results[x]['rmse'])
    best_model = trained_models[best_model_name]
    best_rmse = results[best_model_name]['rmse']

    print(f"\nWinner: {best_model_name} with RMSE: {best_rmse:.4f}")

    # 6. Generate Visualizations
    print("\nGenerating Visualizations...")
    feature_names = df.drop(columns=['MedHouseVal']).columns.tolist()
    
    # Plot performance comparison
    plot_model_comparison(rmse_results)
    
    # Plot feature importance for best model (if supported)
    if hasattr(best_model, 'feature_importances_'):
        plot_feature_importance(best_model, feature_names, title=f"Feature Importance - {best_model_name}")

    # 7. Save artifacts
    print(f"Saving artifacts to 'models/'...")
    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(feature_means, meta_path)
    
    # 8. Log Final Winner to MLflow Global Run
    with logger.start_run(run_name="Final_Results"):
        logger.log_params({"best_model": best_model_name})
        logger.log_metrics({"final_rmse": best_rmse})
        # Log report plots as artifacts
        import mlflow
        if os.path.exists("reports/model_comparison.png"):
            mlflow.log_artifact("reports/model_comparison.png")
        if os.path.exists("reports/feature_importance.png"):
            mlflow.log_artifact("reports/feature_importance.png")
    
    return trained_models

if __name__ == "__main__":
    train()
