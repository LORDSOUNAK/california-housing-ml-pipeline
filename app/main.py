from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from app.predict import Predictor

app = FastAPI(
    title="California Housing Price Prediction API",
    description="A FastAPI server for predicting housing prices using a trained Random Forest model.",
    version="1.0.0"
)

# Paths to model artifacts
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, '..', 'models', 'model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, '..', 'models', 'scaler.pkl')
META_PATH = os.path.join(BASE_DIR, '..', 'models', 'metadata.pkl')

# Lazy initialization of the Predictor
predictor = None

def get_predictor():
    global predictor
    if predictor is None:
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError("Model artifacts not found. Please run Training first.")
        predictor = Predictor(MODEL_PATH, SCALER_PATH, META_PATH)
    return predictor

class HouseFeatures(BaseModel):
    """
    Requested input schema for housing predictions.
    Missing features are imputed using dataset means.
    """
    median_income: float
    house_age: float
    rooms: float
    population: float

@app.get("/")
def read_root():
    return {"status": "online", "message": "Housing Prediction API is ready."}

@app.post("/predict")
def predict(features: HouseFeatures):
    """
    Predicts house value based on provided features.
    """
    try:
        pred_engine = get_predictor()
        prediction = pred_engine.predict(features.dict())
        return {
            "prediction": round(prediction, 4),
            "unit": "$100k"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
