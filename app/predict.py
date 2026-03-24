import joblib
import pandas as pd
import os
import sys

# Add src to path to import engineering and preprocessing logic
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from feature_engineering import engineer_features

class Predictor:
    def __init__(self, model_path, scaler_path, meta_path):
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_means = joblib.load(meta_path)
        
        # Mapping from user input keys to dataset feature names
        self.key_mapping = {
            "median_income": "MedInc",
            "house_age": "HouseAge",
            "rooms": "AveRooms",
            "population": "Population"
        }
    
    def predict(self, input_data: dict):
        """
        Runs prediction on a single input dictionary.
        Maps user keys and fills missing features with training means.
        """
        # 1. Map user keys to dataset names
        mapped_input = {self.key_mapping.get(k, k): v for k, v in input_data.items()}
        
        # 2. Fill missing features with dataset means
        full_data = self.feature_means.copy()
        full_data.update(mapped_input)
        
        # 3. Create DataFrame (ensuring correct column order)
        # We need to exclude engineered features before engineering and target
        # Our training data had: MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude
        core_features = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
        df = pd.DataFrame([full_data])[core_features]
        
        # 4. Feature Engineering
        df = engineer_features(df)
        
        # 5. Scaling
        X_scaled = self.scaler.transform(df)
        
        # 6. Predict
        prediction = self.model.predict(X_scaled)
        return float(prediction[0])

if __name__ == "__main__":
    # Test predictor
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(BASE_DIR, "..", "models", "model.pkl")
    scaler_path = os.path.join(BASE_DIR, "..", "models", "scaler.pkl")
    meta_path = os.path.join(BASE_DIR, "..", "models", "metadata.pkl")
    
    if os.path.exists(model_path):
        predictor = Predictor(model_path, scaler_path, meta_path)
        sample_input = {
            "median_income": 5.3,
            "house_age": 20,
            "rooms": 6,
            "population": 500
        }
        res = predictor.predict(sample_input)
        print(f"Prediction: {res}")
    else:
        print("Model artifacts not found. Run training first.")
