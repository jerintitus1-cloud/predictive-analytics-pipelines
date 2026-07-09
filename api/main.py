# api/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import os

app = FastAPI(
    title="Enterprise ML Operations API",
    description="Production API endpoint for customer churn classification and analysis.",
    version="1.0.0"
)

# Define the expected structure for incoming raw customer data
class CustomerData(BaseModel):
    gender: int
    SeniorCitizen: int
    Partner: int
    Dependents: int
    tenure: int
    MonthlyCharges: float
    TotalCharges: float

# 1. Health check endpoint to make sure the server is alive
@app.get("/")
def read_root():
    return {"status": "online", "message": "Enterprise ML API is running perfectly."}

# 2. Prediction endpoint for Customer Churn
@app.post("/predict/churn")
def predict_churn(data: CustomerData):
    model_path = "model.pkl"
    
    # Check if the model artifact exists
    if not os.path.exists(model_path):
        raise HTTPException(status_code=500, detail="Model file 'model.pkl' not found. Please train the model first.")
        
    # Load the saved model file
    with open(model_path, "rb") as file:
        model = pickle.load(file)
        
    # Convert input data to the format the model expects
    input_features = [[
        data.gender, data.SeniorCitizen, data.Partner, data.Dependents,
        data.tenure, data.MonthlyCharges, data.TotalCharges
    ]]
    
    # Run the prediction
    prediction = int(model.predict(input_features)[0])
    probability = float(model.predict_proba(input_features)[0][1])
    
    return {
        "churn_prediction": prediction,
        "churn_probability": f"{probability * 100:.2f}%",
        "risk_status": "High Risk" if prediction == 1 else "Low Risk"
    }