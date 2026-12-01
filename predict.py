"""
predict.py
----------
Inference script to detect fraudulent credit card transactions using Logistic Regression.
Supports:
  - Random sample evaluation from the dataset (--sample N)
  - Custom transaction CSV file prediction (--csv <path>)
  - Configurable decision threshold (--threshold 0.5)
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.model import load_model, predict_transaction
from src.data_preprocessing import (
    load_preprocessors, load_data, scale_and_encode_features,
    MERCHANT_CATEGORIES, LOCATION_CITIES, TRANSACTION_TYPES
)


def predict_from_samples(num_samples=6, threshold=0.5, data_path="data/creditcard.csv", models_dir="models"):
    """
    Pick random test samples from the dataset and run fraud detection using Logistic Regression.
    """
    print("[INFO] Loading Logistic Regression model & preprocessors...")
    model = load_model("logistic_regression", save_dir=models_dir)
    scaler_amount, scaler_time, encoder = load_preprocessors(save_dir=models_dir)

    df = load_data(data_path, add_categories=True)

    # Balanced mix of fraud and legit
    n_fraud = min(num_samples // 2 or 1, len(df[df['Class'] == 1]))
    fraud_samples = df[df['Class'] == 1].sample(n=n_fraud, random_state=42)
    legit_samples = df[df['Class'] == 0].sample(n=num_samples - n_fraud, random_state=42)
    test_samples = pd.concat([fraud_samples, legit_samples]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    actuals = test_samples['Class'].tolist()
    amounts = test_samples['Amount'].tolist()
    cities = test_samples['location_city'].tolist()
    merchants = test_samples['merchant_category'].tolist()
    types = test_samples['transaction_type'].tolist()

    # Preprocess (Scale numeric & One-Hot Encode categories)
    X_processed, _, _, _ = scale_and_encode_features(
        test_samples, scaler_amount=scaler_amount, scaler_time=scaler_time, encoder=encoder, fit=False
    )
    if 'Class' in X_processed.columns:
        X_processed.drop('Class', axis=1, inplace=True)

    predictions = predict_transaction(model, X_processed, threshold=threshold)

    print("\n" + "=" * 115)
    print(f"               LOGISTIC REGRESSION FRAUD DETECTION RESULTS (Threshold = {threshold})")
    print("=" * 115)
    print(f"{'#':<3} {'Amount ($)':<11} {'City':<16} {'Merchant':<19} {'Type':<17} {'Actual':<8} {'Predicted':<10} {'Prob':<8} {'Risk':<11} {'Status'}")
    print("-" * 115)

    for i, (pred, act, amt, city, merch, t_type) in enumerate(zip(predictions, actuals, amounts, cities, merchants, types)):
        p_label = "FRAUD" if pred['is_fraud'] == 1 else "LEGIT"
        a_label = "FRAUD" if act == 1 else "LEGIT"
        match = "MATCH" if p_label == a_label else "MISSED"
        print(f"{i+1:<3} ${amt:<10.2f} {city:<16} {merch:<19} {t_type:<17} {a_label:<8} {p_label:<10} {pred['fraud_probability']:<8.4f} {pred['risk_level']:<11} [{match}]")
    print("=" * 115)


def predict_from_csv(csv_path, output_csv="reports/predictions.csv", threshold=0.5, models_dir="models"):
    """
    Predict on transactions provided in a CSV file using Logistic Regression.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Input CSV not found at: {csv_path}")

    print("[INFO] Loading Logistic Regression model & preprocessors...")
    model = load_model("logistic_regression", save_dir=models_dir)
    scaler_amount, scaler_time, encoder = load_preprocessors(save_dir=models_dir)

    print(f"[INFO] Reading transactions from: {csv_path}")
    df = pd.read_csv(csv_path)

    # Preprocess
    X_processed, _, _, _ = scale_and_encode_features(
        df, scaler_amount=scaler_amount, scaler_time=scaler_time, encoder=encoder, fit=False
    )
    if 'Class' in X_processed.columns:
        X_processed.drop('Class', axis=1, inplace=True)

    predictions = predict_transaction(model, X_processed, threshold=threshold)

    results_df = df.copy()
    results_df['is_fraud'] = [p['is_fraud'] for p in predictions]
    results_df['fraud_probability'] = [p['fraud_probability'] for p in predictions]
    results_df['risk_level'] = [p['risk_level'] for p in predictions]

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    results_df.to_csv(output_csv, index=False)
    print(f"[INFO] Predictions saved to: {output_csv}")

    fraud_count = sum(results_df['is_fraud'] == 1)
    print(f"Summary: {len(results_df):,} transactions evaluated | {fraud_count:,} flagged as FRAUD.")
    return results_df


def interactive_terminal_mode(threshold=0.5, models_dir="models"):
    """
    Run interactive fraud detection right inside the terminal.
    Prompts user for Amount, City, Merchant, and Channel.
    """
    print("[INFO] Loading Logistic Regression model & preprocessors...")
    model = load_model("logistic_regression", save_dir=models_dir)
    scaler_amount, scaler_time, encoder = load_preprocessors(save_dir=models_dir)

    print("\n" + "=" * 65)
    print("      INTERACTIVE CREDIT CARD FRAUD DETECTION (TERMINAL)")
    print("=" * 65)

    try:
        amt_str = input("Enter Transaction Amount in USD [e.g. 150.00]: ").strip()
        amount = float(amt_str) if amt_str else 150.0

        print("\nAvailable Cities:\n  " + ", ".join(LOCATION_CITIES))
        city = input("Enter Location (City) [default: Mumbai]: ").strip()
        if city not in LOCATION_CITIES:
            city = "Mumbai"

        print("\nAvailable Merchant Categories:\n  " + ", ".join(MERCHANT_CATEGORIES))
        merchant = input("Enter Merchant Category [default: grocery_supermarket]: ").strip()
        if merchant not in MERCHANT_CATEGORIES:
            merchant = "grocery_supermarket"

        print("\nAvailable Channels:\n  " + ", ".join(TRANSACTION_TYPES))
        t_type = input("Enter Transaction Channel [default: in_store_chip]: ").strip()
        if t_type not in TRANSACTION_TYPES:
            t_type = "in_store_chip"

        input_df = pd.DataFrame([{
            "Time": 1000.0,
            "Amount": amount,
            "merchant_category": merchant,
            "location_city": city,
            "transaction_type": t_type,
            **{f"V{i}": 0.0 for i in range(1, 29)}
        }])

        X_processed, _, _, _ = scale_and_encode_features(
            input_df, scaler_amount=scaler_amount, scaler_time=scaler_time, encoder=encoder, fit=False
        )

        res = predict_transaction(model, X_processed, threshold=threshold)[0]

        print("\n" + "-" * 65)
        print("PREDICTION RESULT:")
        print(f"Status           : {'ALERT: FRAUDULENT' if res['is_fraud'] else 'APPROVED: LEGITIMATE'}")
        print(f"Risk Level       : {res['risk_level']}")
        print(f"Fraud Probability: {res['fraud_probability'] * 100:.2f}%")
        print(f"Decision Boundary: {threshold * 100:.0f}%")
        print("-" * 65)
    except (KeyboardInterrupt, EOFError):
        print("\nExiting interactive mode.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Credit Card Fraud Prediction CLI (Logistic Regression)")
    parser.add_argument("-i", "--interactive", action="store_true",
                        help="Run interactive terminal prompt to test custom transactions")
    parser.add_argument("--sample", type=int, nargs="?", const=6, default=None,
                        help="Run prediction on N random samples from dataset (default 6)")
    parser.add_argument("--csv", type=str, default=None,
                        help="Path to CSV file with transactions to classify")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Decision threshold for fraud probability (default 0.5)")
    parser.add_argument("--output", type=str, default="reports/predictions.csv",
                        help="Output path for batch predictions CSV")

    args = parser.parse_args()

    if args.interactive:
        interactive_terminal_mode(threshold=args.threshold)
    elif args.csv:
        predict_from_csv(args.csv, output_csv=args.output, threshold=args.threshold)
    else:
        samples = args.sample if args.sample is not None else 6
        predict_from_samples(num_samples=samples, threshold=args.threshold)
