from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
model = joblib.load(ROOT / 'models' / 'best_model.joblib')
app = FastAPI(title='Used Car Price Category Prediction API')

class CarDetails(BaseModel):
    vehicle_age_years: float
    kilometers_driven: float
    engine_cc: float
    owner_type: str
    fuel_type: str
    transmission: str
    service_history: str

@app.get('/')
def home():
    return {'message': 'Used Car Price Prediction API is running'}

@app.post('/predict')
def predict(data: CarDetails):
    row = pd.DataFrame([data.model_dump()])
    prediction = model.predict(row)[0]
    return {'predicted_price_category': str(prediction)}
