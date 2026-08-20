import os, json, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.inspection import permutation_importance

SEED=42
rng=np.random.default_rng(SEED)
os.makedirs("data",exist_ok=True); os.makedirs("models",exist_ok=True); os.makedirs("reports",exist_ok=True)

N=2500
amount=np.clip(rng.lognormal(mean=3.2,sigma=1.0,size=N),2,5000)
hour=rng.integers(0,24,N)
distance=np.clip(rng.exponential(25,N),0,300)
merchant_risk=rng.uniform(0,1,N)
velocity=rng.poisson(2,N)
international=rng.choice([0,1],N,p=[.82,.18])
device_change=rng.choice([0,1],N,p=[.88,.12])
account_age=np.clip(rng.gamma(4,180,N),10,2500)
failed_attempts=rng.poisson(.5,N)
audit_group=rng.choice(["Group_A","Group_B"],N,p=[.55,.45])

logit=(
 -5.0
 +0.00045*amount
 +0.018*distance
 +2.2*merchant_risk
 +0.45*velocity
 +1.35*international
 +1.55*device_change
 -0.00045*account_age
 +0.35*failed_attempts
 +1.0*((hour<5).astype(int))
)
prob=1/(1+np.exp(-logit))
fraud=(rng.random(N)<prob).astype(int)

df=pd.DataFrame({
"amount":amount.round(2),
"hour":hour,
"distance_from_home_km":distance.round(2),
"merchant_risk_score":merchant_risk.round(3),
"transactions_last_24h":velocity,
"international":international,
"device_change":device_change,
"account_age_days":account_age.round(0).astype(int),
"failed_attempts":failed_attempts,
"audit_group":audit_group,
"fraud":fraud
})
df.to_csv("data/credit_card_transactions.csv",index=False)

features=[c for c in df.columns if c not in ["fraud","audit_group"]]
X=df[features]; y=df["fraud"]
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y)

model=RandomForestClassifier(
 n_estimators=300,max_depth=10,min_samples_leaf=3,
 class_weight="balanced",random_state=SEED,n_jobs=-1
)
model.fit(Xtr,ytr)
pred=model.predict(Xte); proba=model.predict_proba(Xte)[:,1]

metrics={
"accuracy":float(accuracy_score(yte,pred)),
"precision":float(precision_score(yte,pred,zero_division=0)),
"recall":float(recall_score(yte,pred,zero_division=0)),
"f1":float(f1_score(yte,pred,zero_division=0))
}
json.dump(metrics,open("models/metrics.json","w"),indent=2)
joblib.dump(model,"models/fraud_model.joblib")
json.dump(features,open("models/features.json","w"),indent=2)

# Feature importance
imp=pd.DataFrame({"feature":features,"importance":model.feature_importances_}).sort_values("importance",ascending=False)
imp.to_csv("reports/feature_importance.csv",index=False)
plt.figure(figsize=(8,5)); sns.barplot(data=imp,x="importance",y="feature")
plt.title("Random Forest Feature Importance"); plt.tight_layout()
plt.savefig("reports/feature_importance.png",dpi=160); plt.close()

# Permutation importance
pi=permutation_importance(model,Xte,yte,n_repeats=8,random_state=SEED,scoring="f1")
pidf=pd.DataFrame({"feature":features,"importance":pi.importances_mean}).sort_values("importance",ascending=False)
pidf.to_csv("reports/permutation_importance.csv",index=False)

# Confusion matrix
cm=confusion_matrix(yte,pred)
plt.figure(figsize=(5,4)); sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",
xticklabels=["Genuine","Fraud"],yticklabels=["Genuine","Fraud"])
plt.title("Confusion Matrix"); plt.tight_layout()
plt.savefig("reports/confusion_matrix.png",dpi=160); plt.close()

# SHAP global + local
explainer=shap.TreeExplainer(model)
sv=explainer.shap_values(Xte)
if isinstance(sv,list): sv=sv[1]
elif getattr(sv,"ndim",2)==3: sv=sv[:,:,1]

plt.figure()
shap.summary_plot(sv,Xte,feature_names=features,show=False,max_display=10)
plt.tight_layout(); plt.savefig("reports/shap_summary.png",dpi=160,bbox_inches="tight"); plt.close()

plt.figure()
shap.bar_plot(sv[0],feature_names=features,max_display=10,show=False)
plt.tight_layout(); plt.savefig("reports/shap_local.png",dpi=160,bbox_inches="tight"); plt.close()

# Save local example
sample=Xte.iloc[0].to_dict()
json.dump({k:float(v) for k,v in sample.items()},open("models/sample.json","w"),indent=2)
json.dump({"prediction":int(pred[0]),"fraud_probability":float(proba[0])},
open("models/sample_prediction.json","w"),indent=2)

# Responsible AI fairness audit
audit=df.loc[Xte.index,["audit_group"]].copy()
audit["actual"]=yte; audit["pred"]=pred
groups={}
for g,part in audit.groupby("audit_group"):
    groups[g]={
      "count":int(len(part)),
      "selection_rate":float(part.pred.mean()),
      "recall":float(recall_score(part.actual,part.pred,zero_division=0)),
      "accuracy":float(accuracy_score(part.actual,part.pred))
    }
selection=[v["selection_rate"] for v in groups.values()]
recalls=[v["recall"] for v in groups.values()]
fairness={
 "groups":groups,
 "selection_rate_gap":float(max(selection)-min(selection)),
 "recall_gap":float(max(recalls)-min(recalls))
}
json.dump(fairness,open("models/fairness.json","w"),indent=2)

print("Training complete.")
print(json.dumps(metrics,indent=2))
print(json.dumps(fairness,indent=2))
