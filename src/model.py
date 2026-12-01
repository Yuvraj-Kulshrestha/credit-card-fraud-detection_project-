"""
model.py
--------
Defines, trains, and saves the Logistic Regression model for Credit Card Fraud Detection.
Includes model serialization, inference, and coefficient analysis.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def _safe_print(*args, **kwargs):
    """Print safely without failing when stdout is detached."""
    try:
        print(*args, **kwargs)
    except OSError:
        pass


def get_models():
    """
    Returns dictionary with the Logistic Regression model.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver='lbfgs',
            random_state=42
        )
    }


def get_model():
    """
    Returns a single configured Logistic Regression instance.
    """
    return LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver='lbfgs',
        random_state=42
    )


def train_model(model, X_train, y_train, model_name="Logistic Regression"):
    """
    Train Logistic Regression model and return it.
    """
    _safe_print(f"[INFO] Training: {model_name}...")
    model.fit(X_train, y_train)
    _safe_print(f"[INFO] {model_name} - Training complete.")
    return model


def train_all_models(X_train, y_train):
    """
    Trains the Logistic Regression model.
    """
    models = get_models()
    trained = {}
    for name, model in models.items():
        trained[name] = train_model(model, X_train, y_train, name)
    return trained


def save_model(model, model_name="Logistic Regression", save_dir="models/"):
    """
    Save the trained Logistic Regression model as .pkl file using joblib.
    """
    os.makedirs(save_dir, exist_ok=True)
    filename = model_name.replace(" ", "_").lower() + ".pkl"
    filepath = os.path.join(save_dir, filename)
    joblib.dump(model, filepath)
    _safe_print(f"[INFO] Model saved: {filepath}")
    return filepath


def load_model(model_name="logistic_regression", save_dir="models/"):
    """
    Load saved Logistic Regression model from .pkl file.
    """
    filename = model_name.replace(" ", "_").lower()
    if not filename.endswith(".pkl"):
        filename += ".pkl"
    filepath = os.path.join(save_dir, filename)
    if not os.path.exists(filepath):
        alt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), save_dir, filename)
        if os.path.exists(alt_path):
            filepath = alt_path
        else:
            raise FileNotFoundError(f"Model file not found: {filepath}")
    model = joblib.load(filepath)
    _safe_print(f"[INFO] Model loaded: {filepath}")
    return model


def save_all_models(trained_models, save_dir="models/"):
    """
    Save trained model(s).
    """
    os.makedirs(save_dir, exist_ok=True)
    for name, model in trained_models.items():
        save_model(model, name, save_dir)
    _safe_print(f"[INFO] Models saved to '{save_dir}' directory.")


def get_feature_coefficients(model, feature_names):
    """
    Extract and rank Logistic Regression feature coefficients.
    Positive coefficients increase the probability of fraud;
    negative coefficients decrease it.
    """
    if hasattr(model, 'coef_'):
        coefs = model.coef_[0]
        coef_df = pd.DataFrame({
            'Feature': feature_names,
            'Coefficient': coefs,
            'Abs_Coefficient': np.abs(coefs)
        }).sort_values('Abs_Coefficient', ascending=False)
        return coef_df
    return None


def predict_transaction(model, X_input, threshold=0.5):
    """
    Predict whether transaction(s) are fraudulent using Logistic Regression.
    Returns prediction (0/1), probability, and risk rating.
    """
    probabilities = model.predict_proba(X_input)[:, 1] if hasattr(model, "predict_proba") else model.predict(X_input)

    results = []
    for i in range(len(X_input)):
        prob = float(probabilities[i])
        is_fraud = int(prob >= threshold)
        if prob >= 0.8:
            risk = "HIGH RISK"
        elif prob >= 0.4:
            risk = "MEDIUM RISK"
        else:
            risk = "LOW RISK"

        results.append({
            "is_fraud": is_fraud,
            "fraud_probability": round(prob, 4),
            "risk_level": risk
        })
    return results


if __name__ == "__main__":
    from data_preprocessing import preprocess_pipeline
    print("[INFO] Training Logistic Regression...")
    X_train, X_test, y_train, y_test, _, _ = preprocess_pipeline()
    lr_model = get_model()
    train_model(lr_model, X_train, y_train)
    save_model(lr_model)
    print("[INFO] Done.")
