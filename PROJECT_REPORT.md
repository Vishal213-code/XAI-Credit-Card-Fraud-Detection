# Explainable AI-Based Credit Card Fraud Detection with Responsible AI

## Abstract
Credit card fraud detection is a classification problem where false positives can inconvenience customers and false negatives can cause financial loss. This mini-project develops a machine-learning decision-support system that predicts whether a transaction is potentially fraudulent and explains the prediction using SHAP and LIME. A Responsible AI layer evaluates group-level performance, transparency, privacy and human oversight.

## 1. Introduction
Fraud detection models can be difficult to trust when their decisions are opaque. Explainable AI helps users understand which transaction characteristics influenced a prediction. Responsible AI adds fairness, accountability, transparency and privacy considerations.

## 2. Problem Statement
Develop an explainable fraud-detection model that can identify suspicious transactions while providing understandable explanations and responsible-AI fairness diagnostics.

## 3. Objectives
1. Generate and preprocess transaction data.
2. Train a Random Forest fraud classifier.
3. Evaluate accuracy, precision, recall and F1.
4. Apply SHAP for global and local explanations.
5. Apply LIME for local explanations.
6. Calculate feature and permutation importance.
7. Perform a Responsible AI fairness audit.
8. Provide a Streamlit interface.
9. Include human-review and privacy safeguards.

## 4. Dataset
The included dataset is synthetic and generated reproducibly by `train_model.py`. Features include transaction amount, hour, distance from home, merchant risk score, recent transaction velocity, international status, device change, account age and failed attempts. `audit_group` is used only for fairness analysis and is excluded from prediction.

## 5. Methodology
Data generation -> train/test split -> Random Forest -> evaluation -> SHAP -> LIME -> feature importance -> fairness audit -> Streamlit visualization.

## 6. Explainable AI
### SHAP
SHAP estimates each feature's contribution to a prediction and is used for both global and local interpretation.

### LIME
LIME creates a local interpretable approximation around one transaction to show influential conditions.

### Feature Importance
Random Forest feature importance and permutation importance provide global views of influential variables.

## 7. Responsible AI
### Fairness
Performance and selection rates are compared between audit groups. The protected/audit attribute is not used as a predictive input.

### Transparency
The dashboard exposes model explanations and evaluation metrics.

### Accountability
The model is explicitly presented as decision support. High-risk transactions should be reviewed by authorized personnel.

### Privacy
The demonstration dataset does not contain names, card numbers, addresses or other direct identifiers.

### Bias
Synthetic data cannot establish real-world fairness. A real system would require representative data, stakeholder review and appropriate fairness criteria.

## 8. Results
After running `python train_model.py`, the generated `models/metrics.json` and `models/fairness.json` contain the actual numerical results for the reproducible run. The dashboard displays them.

## 9. Limitations
- Synthetic data is not a substitute for real banking data.
- Model explanations describe model behaviour, not causal relationships.
- Fairness metrics may conflict.
- Fraud patterns change over time.
- A production system requires security, privacy, monitoring and governance.

## 10. Conclusion
The project demonstrates how fraud prediction can be combined with Explainable AI and Responsible AI. SHAP and LIME improve transparency, while fairness auditing, privacy safeguards and human oversight support more trustworthy deployment.
