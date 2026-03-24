import sys
import os
import joblib

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.visualization import plot_feature_importance

def verify():
    model_path = os.path.join('models', 'model.pkl')
    meta_path = os.path.join('models', 'metadata.pkl')
    output_path = os.path.join('reports', 'feature_importance.png')

    if not os.path.exists(model_path):
        print("Model file not found. Please run training first.")
        return

    # Load model and metadata
    model = joblib.load(model_path)
    metadata = joblib.load(meta_path)
    
    # Feature names are the keys in metadata
    feature_names = list(metadata.keys())
    
    print(f"Loaded model: {type(model).__name__}")
    print(f"Features found: {feature_names}")

    try:
        plot_feature_importance(model, feature_names, output_path=output_path)
        if os.path.exists(output_path):
            print(f"SUCCESS: Visualization created at {output_path}")
        else:
            print("FAILURE: output file does not exist.")
    except Exception as e:
        print(f"FAILURE: An error occurred: {e}")

if __name__ == "__main__":
    verify()
