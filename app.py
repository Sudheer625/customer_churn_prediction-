import streamlit as st
import pandas as pd
import pickle

# -------------------------------
# App Config
# -------------------------------
st.set_page_config(page_title="Customer Churn Prediction", layout="centered")

st.title("📉 Customer Churn Prediction App")
st.write("Enter customer details to predict churn risk.")


# -------------------------------
# Load Model + Metadata
# -------------------------------
@st.cache_resource
def load_model():
    with open("churn_model.pkl", "rb") as f:
        data = pickle.load(f)
    return data["model"], data["features"]


model, feature_columns = load_model()

# -------------------------------
# Feature Importance (GLOBAL – IMPORTANT)
# -------------------------------
feature_importance_df = pd.DataFrame(
    {"feature": feature_columns, "importance": model.feature_importances_}
).sort_values(by="importance", ascending=False)

# -------------------------------
# User Inputs
# -------------------------------
st.subheader("Customer Details")

tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)

monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)

total_charges = st.number_input("Total Charges", min_value=0.0, value=1000.0)

contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

payment_method = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
)

# -------------------------------
# Prepare Input Data (SAFE)
# -------------------------------
input_data = pd.DataFrame(columns=feature_columns)
input_data.loc[0] = 0  # initialize all to zero

# numeric features
if "tenure" in input_data.columns:
    input_data.loc[0, "tenure"] = tenure

if "MonthlyCharges" in input_data.columns:
    input_data.loc[0, "MonthlyCharges"] = monthly_charges

if "TotalCharges" in input_data.columns:
    input_data.loc[0, "TotalCharges"] = total_charges

# categorical: contract
contract_col = f"Contract_{contract}"
if contract_col in input_data.columns:
    input_data.loc[0, contract_col] = 1

# categorical: payment method
payment_col = f"PaymentMethod_{payment_method}"
if payment_col in input_data.columns:
    input_data.loc[0, payment_col] = 1

# -------------------------------
# Prediction + Explanation
# -------------------------------
if st.button("Predict Churn"):

    # Prediction
    churn_prob = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")
    st.write(f"🔢 **Churn Probability:** `{churn_prob:.2f}`")

    if churn_prob >= 0.7:
        st.error("🚨 High Risk of Churn")
    elif churn_prob >= 0.4:
        st.warning("⚠️ Medium Risk of Churn")
    else:
        st.success("✅ Low Risk of Churn")

    # ---------------------------
    # Explanation Section
    # ---------------------------
    st.subheader("🔍 Why this prediction?")

    top_features = feature_importance_df.head(5)

    found_reason = False
    for _, row in top_features.iterrows():
        feature = row["feature"]

        if feature in input_data.columns and input_data.loc[0, feature] != 0:
            st.write(f"- **{feature}** influenced churn risk")
            found_reason = True

    if not found_reason:
        st.write(
            "Prediction is influenced by a combination of multiple features "
            "such as tenure, charges, and contract type."
        )

    st.caption(
        "Explanation based on global feature importance "
        "(business-friendly, production-safe approach)."
    )
