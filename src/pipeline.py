import os
import sys
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_california_data
from feature_engineering import engineer_features
from preprocess import preprocess_data
from train_model import train

def run_pipeline():
    """
    Orchestrates the full ML pipeline:
    Data Load -> Preprocess -> Train -> Evaluate -> Save Model
    """
    try:
        logger.info("Starting ML Pipeline: Data Load -> Preprocess -> Train -> Evaluate -> Save Model")
        
        # 1. Data Load & Feature Engineering
        logger.info("Step 1: Loading Data and Engineering Features...")
        df = load_california_data()
        df = engineer_features(df)
        
        # 2. Preprocess (This is also handled inside train() but we map it here for clarity)
        # In this architecture, train() encapsulates the Preprocess -> Train -> Evaluate -> Save sequence.
        # We call the master train() function which handles the rest of the flow with MLflow integration.
        
        logger.info("Step 2-5: Executing Preprocess -> Train -> Evaluate -> Save Model sequence via train_model module...")
        trained_models = train()
        
        logger.info("Pipeline completed successfully!")
        return trained_models

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_pipeline()
