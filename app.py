# telco_risk_predictor.py

import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# 1. Page Configuration
st.set_page_config(page_title="Telco Churn Predictor", layout="wide")

# 2. Sidebar Navigation
with st.sidebar:
    st.title("TELCO AI")
    selected = st.selectbox("Navigation", ["Risk Predictor"])
    st.divider()
    st.info("AI Engine Online - v2.0.5")

# 3. Load ML Model
try:
    model = joblib.load("best_model_Logistic Regression.pkl")  # replace with your actual model
except:
    st.error("⚠️ Could not load the ML model.")
    model = None

# 4. Risk Predictor
if selected == "Risk Predictor":
    st.title("Predictive Churn Risk")
    st.subheader("Customer Profile Input")

    # Map options to model encoding
    contract_map = {"Month-to-month": 0, "One Year": 1, "Two Year": 2}
    online_security_map = {"No": 0, "Yes": 1, "Unknown": 2}
    tech_support_map = {"No": 0, "Yes": 1, "Unknown": 2}
    online_backup_map = {"No": 0, "Yes": 1, "Unknown": 2}
    dependents_map = {"No": 0, "Yes": 1}

    # Inputs with dataset-based defaults
    churn_score = st.slider("Churn Score", 5, 100, 61)
    contract = st.radio("Contract Type", ["Month-to-month", "One Year", "Two Year"], index=0)
    tenure = st.slider("Tenure (Months)", 0, 72, 29)
    total_charges = st.number_input("Total Charges", 0.0, 9000.0, 1400.55)
    online_security = st.selectbox("Online Security", ["No", "Yes", "Unknown"], index=1)
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "Unknown"], index=1)
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "Unknown"], index=1)
    dependents = st.selectbox("Dependents", ["No", "Yes"], index=0)

    # Create feature vector for model
    input_features = pd.DataFrame([[
        churn_score,
        contract_map[contract],
        tenure,
        online_security_map[online_security],
        tech_support_map[tech_support],
        dependents_map[dependents],
        total_charges,
        online_backup_map[online_backup]
    ]], columns=[
        'Churn Score', 'Contract', 'Tenure Months', 'Online Security',
        'Tech Support', 'Dependents', 'Total Charges', 'Online Backup'
    ])

    # Predict probability
    if model:
        probability = model.predict_proba(input_features)[0][1] * 100
    else:
        probability = 0

    # Display probability gauge
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability,
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "#ff4b4b" if probability > 50 else "#00d4ff"},
            'steps': [{'range': [0, 50], 'color': "rgba(0, 212, 255, 0.1)"}]
        }
    ))
    fig_gauge.update_layout(template="plotly_dark", height=350, paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig_gauge, use_container_width=True)

    # Risk message
    if probability > 50:
        st.warning("⚠️ High Churn Risk")
    else:
        st.success("✅ Low Churn Risk")