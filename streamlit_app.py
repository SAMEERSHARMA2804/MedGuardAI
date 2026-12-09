import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import shap

st.set_page_config(page_title="MedGuardAI 🩺", layout="centered")

st.title("🩺 MedGuardAI – Intelligent Health Risk Predictor")
st.write("An AI-powered health risk prediction app using ML and Explainable AI.")

# Load dataset
df = pd.read_csv('heart.csv')
st.subheader("Sample Dataset")
st.dataframe(df.head())

X = df.drop(columns=['disease'])
y = df['disease']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build Ensemble Model
logreg = LogisticRegression(max_iter=1000)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
xgb = XGBClassifier(eval_metric='logloss')

ensemble = VotingClassifier(estimators=[('lr', logreg), ('rf', rf), ('xgb', xgb)], voting='soft')
ensemble.fit(X_train, y_train)

acc = accuracy_score(y_test, ensemble.predict(X_test))
st.success(f"Model trained successfully with accuracy: {acc:.2f}")

# Input for prediction
st.subheader("🔍 Predict Risk")
age = st.number_input("Age", 20, 100, 45)
chol = st.number_input("Cholesterol", 100, 400, 200)
bp = st.number_input("Blood Pressure", 80, 200, 120)
smoke = st.selectbox("Smoking", ["No", "Yes"])
smoke_val = 1 if smoke == "Yes" else 0

input_data = pd.DataFrame([[age, chol, bp, smoke_val]], columns=["age", "cholesterol", "blood_pressure", "smoking"])
pred = ensemble.predict(input_data)[0]
risk = "High" if pred == 1 else "Low"

st.info(f"🧠 Predicted Disease Risk: **{risk}**")

# Explainability with SHAP
st.subheader("📊 Explainable AI (SHAP)")
explainer = shap.Explainer(ensemble.predict, X_test)
shap_values = explainer(X_test[:1])
shap.plots.waterfall(shap_values[0], show=False)
import matplotlib.pyplot as plt
st.pyplot(plt.gcf())
plt.close()
