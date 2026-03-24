import sys
import os
import joblib
from sklearn.ensemble import RandomForestRegressor
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.mlflow_utils import get_logger

def verify_mlflow():
    print("Verifying MLflow utility...")
    logger = get_logger("Test_Experiment")
    
    # Create dummy model and data
    X = np.random.rand(100, 4)
    y = np.random.rand(100)
    model = RandomForestRegressor(n_estimators=10)
    model.fit(X, y)
    
    with logger.start_run(run_name="Test_Run"):
        logger.log_params({"n_estimators": 10, "random_state": 42})
        logger.log_metrics({"rmse": 0.123, "r2": 0.85})
        logger.log_model(model)
        print("MLflow logging completed successfully.")

if __name__ == "__main__":
    try:
        verify_mlflow()
        print("SUCCESS: MLflow verification script finished without errors.")
    except Exception as e:
        print(f"FAILURE: MLflow verification failed: {e}")
