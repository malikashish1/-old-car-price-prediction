
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

# Load trained model
model = joblib.load("car_model.pkl")


# Input data structure
class CarDetails(BaseModel):
    Car_Name: str
    Year: int
    KM_Driven: int
    Condition: str


# Home API
@app.get("/")
def home():
    return {"message": "Old Car Prediction API is running"}


# Prediction API
@app.post("/predict")
def predict(car: CarDetails):

    data = pd.DataFrame([{
        "Car_Name": car.Car_Name,
        "Year": car.Year,
        "KM_Driven": car.KM_Driven,
        "Condition": car.Condition
    }])

    prediction = model.predict(data)

    return {
        "Car_Name": car.Car_Name,
        "Predicted_Price": round(float(prediction[0]), 2),
        "Currency": "INR Lakhs"
    }
