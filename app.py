import os, json
import pandas as pd
import streamlit as st
from src.model_utils import predict_transaction

st.set_page_config(page_title="XAI Fraud Detection",page_icon="💳",layout="wide")
st.title("💳 Explainable AI-Based Credit Card Fraud Detection")
st.caption("SHAP + LIME-ready XAI dashboard | Responsible AI audit")

if not os.path.exists("models/fraud_model.joblib"):
    st.error("Model missing. Run: python train_model.py")
    st.stop()

metrics=json.load(open("models/metrics.json"))
fairness=json.load(open("models/fairness.json"))

t1,t2,t3,t4=st.tabs(["Fraud Prediction","SHAP Explanations","LIME Explanation","Responsible AI"])

with t1:
    st.subheader("Transaction details")
    c1,c2,c3=st.columns(3)
    with c1:
        amount=st.number_input("Transaction amount",2.0,5000.0,120.0)
        hour=st.slider("Transaction hour",0,23,14)
        distance=st.number_input("Distance from home (km)",0.0,300.0,10.0)
    with c2:
        merchant=st.slider("Merchant risk score",0.0,1.0,0.2)
        velocity=st.number_input("Transactions in last 24h",0,20,2)
        international=st.selectbox("International transaction",[0,1],format_func=lambda x:"Yes" if x else "No")
    with c3:
        device=st.selectbox("New/device changed",[0,1],format_func=lambda x:"Yes" if x else "No")
        age=st.number_input("Account age (days)",10,2500,600)
        failed=st.number_input("Failed attempts",0,10,0)

    values={
    "amount":amount,"hour":hour,"distance_from_home_km":distance,
    "merchant_risk_score":merchant,"transactions_last_24h":velocity,
    "international":international,"device_change":device,
    "account_age_days":age,"failed_attempts":failed}

    if st.button("Check Transaction",type="primary"):
        pred,p=predict_transaction(values)
        if pred: st.error(f"⚠️ FRAUD RISK — probability {p:.1%}")
        else: st.success(f"✅ LIKELY GENUINE — fraud probability {p:.1%}")
        st.info("This prediction is decision support. A human/financial institution should review high-risk transactions.")

with t2:
    st.subheader("SHAP — global and local model explanation")
    st.write("SHAP shows how features contribute to the Random Forest prediction.")
    for img in ["reports/shap_summary.png","reports/shap_local.png","reports/feature_importance.png"]:
        if os.path.exists(img): st.image(img,caption=img.split("/")[-1],use_container_width=True)

with t3:
    st.subheader("LIME — local explanation")
    st.write("The training script saves the model and test sample. Run the separate LIME script to generate the local explanation.")
    st.code("python lime_explanation.py")
    if os.path.exists("reports/lime_explanation.png"):
        st.image("reports/lime_explanation.png",caption="LIME local explanation",use_container_width=True)

with t4:
    st.subheader("Responsible AI fairness audit")
    st.markdown("""
- **Fairness:** group-level error and selection-rate comparisons are reported.
- **Transparency:** SHAP and LIME explanations expose model reasoning.
- **Accountability:** high-risk transactions require human review.
- **Privacy:** the demonstration contains no personally identifying information.
- **Bias awareness:** the audit attribute is not used as a predictive feature.
""")
    st.dataframe(pd.DataFrame(fairness["groups"]).T)
    a,b=st.columns(2)
    a.metric("Selection-rate gap",f'{fairness["selection_rate_gap"]:.3f}')
    b.metric("Recall gap",f'{fairness["recall_gap"]:.3f}')
    st.warning("Fairness metrics are diagnostic indicators. Real deployment requires domain-specific thresholds, representative data and governance.")

st.divider()
st.subheader("Model performance")
c1,c2,c3,c4=st.columns(4)
c1.metric("Accuracy",f'{metrics["accuracy"]:.1%}')
c2.metric("Precision",f'{metrics["precision"]:.1%}')
c3.metric("Recall",f'{metrics["recall"]:.1%}')
c4.metric("F1",f'{metrics["f1"]:.1%}')
if os.path.exists("reports/confusion_matrix.png"):
    st.image("reports/confusion_matrix.png",width=500)
