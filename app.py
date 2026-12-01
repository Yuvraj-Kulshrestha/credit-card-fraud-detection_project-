"""
app.py
------
Streamlit Web Application for Credit Card Fraud Detection (Logistic Regression).
Enriched with Categorical Features: Location (City), Merchant Type, and Transaction Type.
Runs locally at: http://localhost:8501
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.model import load_model, predict_transaction
from src.data_preprocessing import (
    load_preprocessors, load_data, scale_and_encode_features,
    MERCHANT_CATEGORIES, LOCATION_CITIES, TRANSACTION_TYPES
)

st.set_page_config(
    page_title="Credit Card Fraud Detector",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e3a8a;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4b5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border-radius: 8px;
        padding: 1rem;
        border: 1px solid #e2e8f0;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Cache model and preprocessors
@st.cache_resource
def get_model_and_preprocessors():
    model = load_model("logistic_regression", save_dir="models")
    sc_amt, sc_tim, encoder = load_preprocessors(save_dir="models")
    return model, sc_amt, sc_tim, encoder

# Cache dataset samples
@st.cache_data
def get_sample_data():
    df = load_data("data/creditcard.csv", add_categories=True)
    return df

try:
    model, scaler_amount, scaler_time, encoder = get_model_and_preprocessors()
except Exception as e:
    st.error(f"Could not load model or preprocessors. Please run 'python main.py' first. Error: {e}")
    st.stop()

# Header
st.markdown('<div class="main-header">Credit Card Fraud Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Real-time machine learning fraud detection powered by <b>Logistic Regression</b>, <b>SMOTE</b>, and <b>Categorical Feature Engineering</b></div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("Model Dashboard")
    st.markdown("**Algorithm:** Logistic Regression")
    st.markdown("**Class Balancing:** SMOTE (50:50)")
    st.markdown("**Features:** Amount, Time, V1-V28, Merchant Type, City, Channel")
    st.divider()
    
    st.metric("Recall (Fraud Rate)", "94.90%", help="93 out of 98 fraud cases detected in test set")
    st.metric("ROC-AUC Score", "0.9985")
    st.metric("Overall Accuracy", "99.25%")
    
    st.divider()
    threshold = st.slider("Decision Threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05,
                          help="Lower threshold = higher fraud recall; higher threshold = higher precision")

# Tabs
tab1, tab2, tab3 = st.tabs(["Live Transaction Tester", "Batch CSV Upload", "Visual Analytics"])

# ==================== TAB 1 ====================
with tab1:
    st.subheader("Test Individual Transaction")
    st.write("Pick a sample transaction from the dataset or customize values (including location, merchant type, and channel) to evaluate.")

    try:
        df_samples = get_sample_data()
        col_btn1, col_btn2, _ = st.columns([1, 1, 2])
        
        if "input_row" not in st.session_state:
            st.session_state.input_row = df_samples.sample(1, random_state=42).iloc[0]
            st.session_state.actual_label = int(st.session_state.input_row["Class"])
            st.session_state.sample_version = 0

        with col_btn1:
            if st.button("Load Random Legitimate Transaction", width="stretch"):
                legit_row = df_samples[df_samples['Class'] == 0].sample(1).iloc[0]
                st.session_state.input_row = legit_row
                st.session_state.actual_label = 0
                st.session_state.sample_version = st.session_state.get("sample_version", 0) + 1

        with col_btn2:
            if st.button("Load Random Fraudulent Transaction", width="stretch"):
                fraud_row = df_samples[df_samples['Class'] == 1].sample(1).iloc[0]
                st.session_state.input_row = fraud_row
                st.session_state.actual_label = 1
                st.session_state.sample_version = st.session_state.get("sample_version", 0) + 1

    except Exception:
        df_samples = None

    row = st.session_state.get("input_row", None)
    actual_label = st.session_state.get("actual_label", None)
    sample_ver = st.session_state.get("sample_version", 0)

    # 1. Categorical Feature Inputs
    st.markdown("#### Categorical Context")
    cat_c1, cat_c2, cat_c3 = st.columns(3)

    default_city = str(row["location_city"]) if (row is not None and "location_city" in row) else "Mumbai"
    default_merchant = str(row["merchant_category"]) if (row is not None and "merchant_category" in row) else "grocery_supermarket"
    default_type = str(row["transaction_type"]) if (row is not None and "transaction_type" in row) else "in_store_chip"

    with cat_c1:
        city_idx = LOCATION_CITIES.index(default_city) if default_city in LOCATION_CITIES else 0
        city_val = st.selectbox("Location (City)", options=LOCATION_CITIES, index=city_idx, key=f"city_{sample_ver}")
    with cat_c2:
        merch_idx = MERCHANT_CATEGORIES.index(default_merchant) if default_merchant in MERCHANT_CATEGORIES else 0
        merch_val = st.selectbox("Merchant Category", options=MERCHANT_CATEGORIES, index=merch_idx, key=f"merch_{sample_ver}")
    with cat_c3:
        type_idx = TRANSACTION_TYPES.index(default_type) if default_type in TRANSACTION_TYPES else 0
        type_val = st.selectbox("Transaction Channel / Type", options=TRANSACTION_TYPES, index=type_idx, key=f"type_{sample_ver}")

    # 2. Numeric Features
    with st.expander("View or Edit Numerical Features (Amount, Time, PCA)", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            time_val = st.number_input("Time (seconds)", value=float(row["Time"]) if row is not None else 1000.0, format="%.2f", key=f"time_{sample_ver}")
            amount_val = st.number_input("Amount ($)", value=float(row["Amount"]) if row is not None else 50.0, min_value=0.0, format="%.2f", key=f"amount_{sample_ver}")
        with c2:
            v14_val = st.number_input("V14 (Top Predictive Behavioral Feature)", value=float(row["V14"]) if row is not None else -4.0, format="%.4f", key=f"v14_{sample_ver}")
            v4_val  = st.number_input("V4 (Fraud Correlation)", value=float(row["V4"]) if row is not None else 3.5, format="%.4f", key=f"v4_{sample_ver}")

    if st.button("Run Fraud Prediction", type="primary", width="stretch"):
        # Prepare feature vector
        if row is not None and df_samples is not None:
            feat_dict = {col: row[col] for col in df_samples.columns if col not in ['Class', 'merchant_category', 'location_city', 'transaction_type']}
        else:
            feat_dict = {f"V{i}": 0.0 for i in range(1, 29)}

        feat_dict["Time"] = time_val
        feat_dict["Amount"] = amount_val
        feat_dict["V14"] = v14_val
        feat_dict["V4"] = v4_val
        feat_dict["merchant_category"] = merch_val
        feat_dict["location_city"] = city_val
        feat_dict["transaction_type"] = type_val

        input_df = pd.DataFrame([feat_dict])
        
        # Scale Amount & Time and One-Hot Encode Categorical Features
        input_processed, _, _, _ = scale_and_encode_features(
            input_df, scaler_amount=scaler_amount, scaler_time=scaler_time, encoder=encoder, fit=False
        )

        # Predict
        res = predict_transaction(model, input_processed, threshold=threshold)[0]
        prob = res["fraud_probability"]
        is_fraud = res["is_fraud"]
        risk = res["risk_level"]

        st.divider()
        st.subheader("Prediction Result")
        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            if is_fraud:
                st.error(f"### ALERT: FRAUDULENT TRANSACTION\n**Risk Level:** {risk}")
            else:
                st.success(f"### TRANSACTION APPROVED\n**Status:** Legitimate | **Risk Level:** {risk}")

            if actual_label is not None:
                actual_text = "Fraudulent (1)" if actual_label == 1 else "Legitimate (0)"
                match_text = "Match" if is_fraud == actual_label else "Discrepancy"
                st.caption(f"Ground Truth Label: **{actual_text}** ({match_text})")

            st.write(f"**Transaction Context:** {city_val} | {merch_val} | {type_val}")

        with res_col2:
            st.metric("Fraud Probability Score", f"{prob*100:.2f}%")
            st.progress(float(prob))
            st.caption(f"Decision Boundary: {threshold*100:.0f}%")

# ==================== TAB 2 ====================
with tab2:
    st.subheader("Upload Batch CSV")
    st.write("Upload a CSV file containing transactions (Amount, Time, V1-V28, and optional location/merchant columns).")
    
    uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write(f"Loaded {len(batch_df)} transactions.")
        
        if st.button("Process Batch"):
            X_batch_processed, _, _, _ = scale_and_encode_features(
                batch_df, scaler_amount=scaler_amount, scaler_time=scaler_time, encoder=encoder, fit=False
            )
            if 'Class' in X_batch_processed.columns:
                X_batch_processed.drop('Class', axis=1, inplace=True)

            preds = predict_transaction(model, X_batch_processed, threshold=threshold)
            
            output_df = batch_df.copy()
            output_df["Predicted_Fraud"] = [p["is_fraud"] for p in preds]
            output_df["Fraud_Probability"] = [p["fraud_probability"] for p in preds]
            output_df["Risk_Level"] = [p["risk_level"] for p in preds]

            st.dataframe(output_df.head(20))
            frauds_found = sum(output_df["Predicted_Fraud"] == 1)
            st.warning(f"Flagged {frauds_found} out of {len(output_df)} transactions as potentially fraudulent.")

# ==================== TAB 3 ====================
with tab3:
    st.subheader("Logistic Regression Evaluation Visualizations")
    figures = [
        ("Confusion Matrix", "reports/figures/confusion_matrix.png"),
        ("Receiver Operating Characteristic (ROC)", "reports/figures/roc_curve.png"),
        ("Precision-Recall Curve", "reports/figures/precision_recall_curve.png"),
        ("Decision Threshold Trade-offs", "reports/figures/threshold_analysis.png"),
        ("Feature Coefficients (Odds Multipliers)", "reports/figures/coefficients.png"),
        ("Class Imbalance", "reports/figures/class_distribution.png"),
        ("Amount Distribution", "reports/figures/amount_distribution.png"),
    ]

    for title, img_path in figures:
        if os.path.exists(img_path):
            st.write(f"#### {title}")
            st.image(img_path, width="stretch")
            st.divider()
