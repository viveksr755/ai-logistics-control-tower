from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import warnings

warnings.filterwarnings('ignore')

# 1. Initialize the FastAPI app
app = FastAPI(
    title="Logistics ETA Predictor",
    description="API to predict if a shipment will be delayed.",
    version="1.0.0"
)

# 2. Load the model and columns on startup
try:
    print("Loading model...")
    model_data = joblib.load('eta_model.pkl')
    model = model_data['model']
    expected_columns = model_data['columns']
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model. Make sure 'eta_model.pkl' exists. Details: {e}")

# 3. Define the incoming data schema using Pydantic
class ShipmentData(BaseModel):
    carrier_name: str
    risk_flag: int
    est_transit_days: int

# 4. Create the prediction endpoint
@app.post("/predict")
def predict_delay(data: ShipmentData):
    try:
        # Convert the incoming JSON payload into a Pandas DataFrame
        input_df = pd.DataFrame([data.model_dump()])

        # Apply the exact same transformations we did in training (One-Hot Encoding)
        input_df = pd.get_dummies(input_df, columns=['carrier_name'])

        # Critical MLE Step: Realign columns! 
        # The user might only send 'FedEx', but the model expects columns for ALL carriers.
        # We fill missing carrier columns with 0.
        for col in expected_columns:
            if col not in input_df.columns:
                input_df[col] = 0
                
        # Ensure the column order matches the training data exactly
        input_df = input_df[expected_columns]

        # Make the prediction
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1]) # Get probability of class 1

        # Return a clean JSON response
        return {
            "is_delayed": bool(prediction),
            "delay_probability": round(probability, 4),
            "status": "success"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Health check endpoint
@app.get("/")
def read_root():
    return {"message": "Logistics ETA Predictor API is running."}