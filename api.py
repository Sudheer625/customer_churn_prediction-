from fastapi import FastAPI
import pickle
import pandas as pd

app = FastAPI(
    title="Customer Churn Prediction API",
    description="FastAPI backend for ML churn prediction",
    version="1.0"
)

# -------------------------------
# Load Model at Startup
# -------------------------------
with open("churn_model.pkl", "rb") as f:
    saved_data = pickle.load(f)

model = saved_data["model"]
feature_columns = saved_data["features"]

# -------------------------------
# Health Check Endpoint
# -------------------------------
@app.get("/")
def home():
    return {"message": "Churn Prediction API is running"}



from pydantic import BaseModel

# -------------------------------
# Request Schema
# -------------------------------
class ChurnRequest(BaseModel):
    tenure: int
    MonthlyCharges: float
    TotalCharges: float
    Contract: str
    PaymentMethod: str


# -------------------------------
# Prediction Endpoint
# -------------------------------
@app.post("/predict")
def predict_churn(data: ChurnRequest):

    # Create empty input frame with training features
    input_df = pd.DataFrame(columns=feature_columns)
    input_df.loc[0] = 0

    # Fill numeric features
    if "tenure" in input_df.columns:
        input_df.loc[0, "tenure"] = data.tenure

    if "MonthlyCharges" in input_df.columns:
        input_df.loc[0, "MonthlyCharges"] = data.MonthlyCharges

    if "TotalCharges" in input_df.columns:
        input_df.loc[0, "TotalCharges"] = data.TotalCharges

    # Handle categorical features
    contract_col = f"Contract_{data.Contract}"
    if contract_col in input_df.columns:
        input_df.loc[0, contract_col] = 1

    payment_col = f"PaymentMethod_{data.PaymentMethod}"
    if payment_col in input_df.columns:
        input_df.loc[0, payment_col] = 1

    # Prediction
    churn_prob = model.predict_proba(input_df)[0][1]

    # Risk classification
    if churn_prob >= 0.7:
        risk = "High"
    elif churn_prob >= 0.4:
        risk = "Medium"
    else:
        risk = "Low"

    return {
        "churn_probability": round(float(churn_prob), 2),
        "risk_level": risk
    }