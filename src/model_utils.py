import joblib, pandas as pd

FEATURES=[
"amount","hour","distance_from_home_km","merchant_risk_score",
"transactions_last_24h","international","device_change",
"account_age_days","failed_attempts"
]

def predict_transaction(values):
    model=joblib.load("models/fraud_model.joblib")
    row=pd.DataFrame([values])[FEATURES]
    p=float(model.predict_proba(row)[0,1])
    return int(p>=0.5),p
