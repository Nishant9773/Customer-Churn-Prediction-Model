# Customer Churn Prediction Model

Machine-learning pipeline predicting whether a telecom customer will churn (leave the service), built on the Telco Customer Churn dataset.

## Overview

- **Problem:** binary classification — `Churn` = Yes/No.
- **Dataset:** `data.csv` — 7,043 customers, 20 features (demographics, services, contract, billing) + target.
- **Goal:** flag at-risk customers so retention actions can target them.

## Pipeline

1. **Load & clean** — drop `customerID`, convert `TotalCharges` to float (blank → 0 for tenure-0 customers).
2. **EDA** — histograms, box plots, correlation heatmap, categorical count plots.
3. **Preprocessing** — label-encode categorical features (encoders saved to `encoders.pkl`), 80/20 train-test split.
4. **Class imbalance** — SMOTE on training set only.
5. **Model selection** — 5-fold CV on Decision Tree, Random Forest, XGBoost; Random Forest scored best.
6. **Evaluation** — accuracy, confusion matrix, classification report on held-out test set.
7. **Inference** — saved model (`customer_churn_model.pkl`) + encoders predict churn and probability for a new customer.

## Repository Structure

```
.
├── Customer_churn_prediction_model.ipynb   # Full workflow: EDA → training → inference
├── data.csv                                # Telco customer dataset
├── customer_churn_model.pkl                # Trained model + feature names
├── encoders.pkl                            # Fitted LabelEncoders for categorical columns
└── README.md
```

## Tech Stack

Python · pandas · NumPy · scikit-learn · imbalanced-learn (SMOTE) · XGBoost · matplotlib · seaborn

## Setup

```bash
git clone https://github.com/Nishant9773/Customer-Churn-Prediction-Model.git
cd Customer-Churn-Prediction-Model
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost jupyter
jupyter notebook Customer_churn_prediction_model.ipynb
```

## Predicting for a New Customer

```python
import pickle, pandas as pd

model_data = pickle.load(open("customer_churn_model.pkl", "rb"))
encoders   = pickle.load(open("encoders.pkl", "rb"))
model, features = model_data["model"], model_data["feature_names"]

customer = pd.DataFrame([{ ... }])            # same columns as data.csv, minus customerID & Churn
for col, enc in encoders.items():
    if col in customer: customer[col] = enc.transform(customer[col])

print(model.predict(customer[features]), model.predict_proba(customer[features])[:, 1])
```

## Author

**Nishant Pandey** — B.Tech Electrical Engineering, IIT Gandhinagar (IITGN)  
[GitHub](https://github.com/Nishant9773)
