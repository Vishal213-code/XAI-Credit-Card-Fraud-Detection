import os, joblib
import pandas as pd
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer

os.makedirs("reports",exist_ok=True)
model=joblib.load("models/fraud_model.joblib")
df=pd.read_csv("data/credit_card_transactions.csv")
features=[
"amount","hour","distance_from_home_km","merchant_risk_score",
"transactions_last_24h","international","device_change",
"account_age_days","failed_attempts"
]
X=df[features].values
y=df["fraud"].values

explainer=LimeTabularExplainer(
    X,feature_names=features,class_names=["Genuine","Fraud"],
    mode="classification",random_state=42
)
exp=explainer.explain_instance(X[0],model.predict_proba,num_features=8)

items=exp.as_list()
labels=[x[0] for x in items][::-1]
values=[x[1] for x in items][::-1]

plt.figure(figsize=(9,5))
plt.barh(labels,values)
plt.axvline(0,linewidth=1)
plt.title("LIME Local Explanation")
plt.xlabel("Contribution to local prediction")
plt.tight_layout()
plt.savefig("reports/lime_explanation.png",dpi=160)
plt.close()

with open("reports/lime_explanation.txt","w",encoding="utf-8") as f:
    for rule,weight in items:
        f.write(f"{rule}: {weight:.4f}\\n")
print("LIME explanation created.")
