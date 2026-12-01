"""
main.py
-------
Main execution script for Credit Card Fraud Detection using Logistic Regression.
Pipeline steps:
1. Load dataset & exploratory data analysis (EDA)
2. Feature scaling (Amount & Time) & Stratified Train-Test split
3. SMOTE balancing
4. Logistic Regression model training
5. Model evaluation (Confusion Matrix, ROC, Precision-Recall, Threshold Analysis)
6. Feature coefficient analysis (interpreting log-odds)
7. Model serialization (logistic_regression.pkl & scalers)
8. Live transaction prediction demonstration
"""

import os
import sys
import time

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_preprocessing import (
    load_data, explore_data, scale_and_encode_features, save_preprocessors,
    split_data, apply_smote
)
from src.model import (
    get_model, train_model, save_model, get_feature_coefficients,
    predict_transaction
)
from src.evaluate import (
    get_metrics, plot_confusion_matrix, plot_roc_curve,
    plot_precision_recall_curve, plot_coefficients,
    plot_threshold_analysis, plot_class_distribution,
    plot_amount_distribution
)


def run_pipeline(data_path="data/creditcard.csv", models_dir="models", reports_dir="reports/figures"):
    """
    Executes the Logistic Regression fraud detection pipeline.
    """
    start_time = time.time()
    print("=" * 70)
    print("   CREDIT CARD FRAUD DETECTION - LOGISTIC REGRESSION PIPELINE")
    print("=" * 70)

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    # 1. Load Data
    print("\n[STEP 1/7] Loading Dataset...")
    df = load_data(data_path)
    explore_data(df)

    # EDA Visualizations
    print("[INFO] Generating Exploratory Data Analysis plots...")
    plot_class_distribution(df)
    plot_amount_distribution(df)

    # 2. Scale Features & Encode Categorical Attributes
    print("\n[STEP 2/7] Preprocessing, Scaling & Categorical One-Hot Encoding...")
    df_scaled, scaler_amount, scaler_time, encoder = scale_and_encode_features(df, fit=True)
    save_preprocessors(scaler_amount, scaler_time, encoder, save_dir=models_dir)

    # 3. Stratified Train-Test Split
    print("\n[STEP 3/7] Train-Test Split (80% Train, 20% Test, Stratified)...")
    X_train, X_test, y_train, y_test = split_data(df_scaled, test_size=0.2, random_state=42)

    # 4. SMOTE Balancing
    print("\n[STEP 4/7] Applying SMOTE Oversampling...")
    X_train_res, y_train_res = apply_smote(X_train, y_train, random_state=42)

    # 5. Train Logistic Regression
    print("\n[STEP 5/7] Training Logistic Regression...")
    model = get_model()
    train_model(model, X_train_res, y_train_res, model_name="Logistic Regression")

    # Save model
    print("\n[STEP 6/7] Saving Trained Logistic Regression Model...")
    save_model(model, "logistic_regression", save_dir=models_dir)

    # 6. Comprehensive Evaluation
    print("\n[STEP 7/7] Evaluating Logistic Regression...")
    metrics = get_metrics(model, X_test, y_test, model_name="Logistic Regression", threshold=0.5)

    print("[INFO] Generating evaluation charts...")
    plot_confusion_matrix(model, X_test, y_test, model_name="Logistic Regression")
    plot_roc_curve(model, X_test, y_test, model_name="Logistic Regression")
    plot_precision_recall_curve(model, X_test, y_test, model_name="Logistic Regression")
    plot_threshold_analysis(model, X_test, y_test)

    # Feature Coefficients
    coef_df = get_feature_coefficients(model, X_train.columns.tolist())
    if coef_df is not None:
        plot_coefficients(coef_df, top_n=12)
        print("\nTop 5 Features Increasing Fraud Odds (+ Coefficient):")
        print(coef_df[coef_df['Coefficient'] > 0].head(5)[['Feature', 'Coefficient']].to_string(index=False))
        print("\nTop 5 Features Decreasing Fraud Odds (- Coefficient):")
        print(coef_df[coef_df['Coefficient'] < 0].sort_values('Coefficient').head(5)[['Feature', 'Coefficient']].to_string(index=False))

    # 7. Live Sample Inference
    print("\n" + "=" * 70)
    print("               LIVE INFERENCE DEMONSTRATION")
    print("=" * 70)
    sample_indices = list(y_test[y_test == 0].head(3).index) + list(y_test[y_test == 1].head(3).index)
    X_samples = X_test.loc[sample_indices]
    y_actual = y_test.loc[sample_indices].tolist()

    preds = predict_transaction(model, X_samples)
    for i, (p, act) in enumerate(zip(preds, y_actual)):
        pred_label = "FRAUD" if p['is_fraud'] == 1 else "LEGITIMATE"
        act_label = "FRAUD" if act == 1 else "LEGITIMATE"
        match = "Correct" if pred_label == act_label else "Misclassified"
        print(f"Sample #{i+1}: Pred = {pred_label:<10} | Actual = {act_label:<10} | Prob = {p['fraud_probability']:.4f} | Risk = {p['risk_level']:<11} | [{match}]")

    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"Logistic Regression pipeline completed in {total_time:.2f} seconds.")
    print(f"Model file       : {models_dir}/logistic_regression.pkl")
    print(f"Preprocessors    : {models_dir}/scaler_amount.pkl, {models_dir}/scaler_time.pkl, {models_dir}/encoder.pkl")
    print(f"Figures saved to : {reports_dir}/")
    print("=" * 70)
    return metrics


if __name__ == "__main__":
    run_pipeline()
