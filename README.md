# ML Pipeline Project

This project implements a modular ML pipeline for housing price prediction.

## Structure
- `/app`: FastAPI web server and prediction logic.
- `/src`: Core pipeline modules (loading, preprocessing, feature engineering, training, evaluation).
- `/models`: Saved model artifacts.
- `/notebooks`: Jupyter notebooks for exploration.
- `/data`: Datasets.

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Train model: `python src/train_model.py`
3. Start API: `uvicorn app.main:app --reload`
