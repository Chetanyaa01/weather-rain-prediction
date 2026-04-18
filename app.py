from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Dict, Any
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

app = FastAPI(title="Weather Rain Prediction API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models
models = {}
model_names = [
    'logistic_regression', 'decision_tree', 'random_forest', 
    'gradient_boosting', 'xgboost', 'lightgbm', 'voting_ensemble'
]

for model_name in model_names:
    model_path = f'models/{model_name}.pkl'
    if os.path.exists(model_path):
        try:
            models[model_name] = joblib.load(model_path)
            print(f"Loaded {model_name}")
        except Exception as e:
            print(f"Error loading {model_name}: {e}")

# Load scaler and feature columns
scaler = joblib.load('models/scaler.pkl') if os.path.exists('models/scaler.pkl') else None
feature_columns = joblib.load('models/feature_columns.pkl') if os.path.exists('models/feature_columns.pkl') else None

class WeatherData(BaseModel):
    temperature: float
    humidity: float
    pressure: float
    wind_speed: float
    cloud_cover: float
    visibility: float
    dew_point: float
    precipitation: float

class BatchPredictionRequest(BaseModel):
    data: List[WeatherData]

@app.get("/")
async def root():
    return {
        "message": "Weather Rain Prediction API",
        "available_models": list(models.keys()),
        "features": feature_columns
    }

@app.get("/models")
async def get_models():
    """Get list of available models"""
    return {
        "models": list(models.keys()),
        "default_model": "random_forest" if "random_forest" in models else None
    }

@app.post("/predict/{model_name}")
async def predict(model_name: str, weather_data: WeatherData):
    """Predict rain using specific model"""
    
    if model_name not in models:
        raise HTTPException(status_code=404, detail=f"Model {model_name} not found")
    
    model = models[model_name]
    
    # Prepare input data
    input_dict = weather_data.dict()
    input_df = pd.DataFrame([input_dict])[feature_columns]
    
    # Scale features
    input_scaled = scaler.transform(input_df)
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0] if hasattr(model, 'predict_proba') else [None, None]
    
    return {
        "model": model_name,
        "prediction": int(prediction),
        "will_rain": bool(prediction),
        "probability": {
            "no_rain": float(probability[0]) if probability[0] is not None else None,
            "rain": float(probability[1]) if probability[1] is not None else None
        },
        "input_data": input_dict,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/predict/all")
async def predict_all(weather_data: WeatherData):
    """Predict using all models and return ensemble result"""
    
    predictions = {}
    probabilities = {}
    
    for model_name, model in models.items():
        input_df = pd.DataFrame([weather_data.dict()])[feature_columns]
        input_scaled = scaler.transform(input_df)
        
        pred = model.predict(input_scaled)[0]
        prob = model.predict_proba(input_scaled)[0] if hasattr(model, 'predict_proba') else [None, None]
        
        predictions[model_name] = int(pred)
        probabilities[model_name] = {
            "no_rain": float(prob[0]) if prob[0] is not None else None,
            "rain": float(prob[1]) if prob[1] is not None else None
        }
    
    # Ensemble prediction (majority voting)
    ensemble_pred = 1 if sum(predictions.values()) > len(predictions) / 2 else 0
    ensemble_prob = np.mean([p.get('rain', 0) for p in probabilities.values() if p.get('rain') is not None])
    
    return {
        "individual_predictions": predictions,
        "individual_probabilities": probabilities,
        "ensemble": {
            "prediction": ensemble_pred,
            "will_rain": bool(ensemble_pred),
            "probability": float(ensemble_prob)
        },
        "input_data": weather_data.dict(),
        "timestamp": datetime.now().isoformat()
    }

@app.post("/predict/batch")
async def predict_batch(request: BatchPredictionRequest):
    """Batch prediction for multiple weather data points"""
    
    if "random_forest" not in models:
        raise HTTPException(status_code=404, detail="Random Forest model not found")
    
    model = models["random_forest"]
    
    # Prepare batch data
    batch_data = [data.dict() for data in request.data]
    batch_df = pd.DataFrame(batch_data)[feature_columns]
    
    # Scale features
    batch_scaled = scaler.transform(batch_df)
    
    # Make predictions
    predictions = model.predict(batch_scaled)
    probabilities = model.predict_proba(batch_scaled)
    
    results = []
    for i, pred in enumerate(predictions):
        results.append({
            "index": i,
            "prediction": int(pred),
            "will_rain": bool(pred),
            "probability_rain": float(probabilities[i][1]),
            "input_data": batch_data[i]
        })
    
    return {
        "total_predictions": len(results),
        "rain_count": sum(1 for r in results if r['will_rain']),
        "no_rain_count": sum(1 for r in results if not r['will_rain']),
        "results": results,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/model-info/{model_name}")
async def get_model_info(model_name: str):
    """Get information about a specific model"""
    
    if model_name not in models:
        raise HTTPException(status_code=404, detail=f"Model {model_name} not found")
    
    model = models[model_name]
    
    return {
        "model_name": model_name,
        "model_type": type(model).__name__,
        "features": feature_columns,
        "is_fitted": hasattr(model, "classes_")
    }

# Mount static files for frontend
app.mount("/frontend", StaticFiles(directory="frontend", html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)