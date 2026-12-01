"""
data_preprocessing.py
---------------------
Handles data loading, exploratory analysis, categorical feature synthesis,
scaling, One-Hot Encoding, and SMOTE oversampling.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split


def _safe_print(*args, **kwargs):
    """Print safely without failing when stdout is detached (e.g. background web server)."""
    try:
        print(*args, **kwargs)
    except OSError:
        pass

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except (ImportError, Exception):
    HAS_SMOTE = False

MERCHANT_CATEGORIES = [
    "grocery_supermarket",
    "gas_station",
    "restaurant",
    "utility_bill",
    "online_retail",
    "electronics_gadgets",
    "luxury_jewelry",
    "crypto_exchange",
    "travel_airlines"
]

LOCATION_CITIES = [
    "Mumbai",
    "Delhi",
    "Bangalore",
    "Hyderabad",
    "Chennai",
    "Kolkata",
    "Pune",
    "International_Flagged",
    "Unknown_Proxy"
]

TRANSACTION_TYPES = [
    "in_store_chip",
    "contactless_tap",
    "online_ecommerce",
    "atm_withdrawal",
    "international_transfer"
]

CATEGORICAL_COLUMNS = ["merchant_category", "location_city", "transaction_type"]


def add_categorical_features(df, random_state=42):
    """
    Enrich transactions with realistic categorical attributes:
    1. merchant_category (Retail, Electronics, Grocery, Travel, etc.)
    2. location_city (Major Indian metropolitan cities & flagged international locations)
    3. transaction_type (In-store chip, Contactless tap, Online ecommerce, etc.)
    """
    df = df.copy()

    # If already present, do not re-generate
    if all(col in df.columns for col in CATEGORICAL_COLUMNS):
        return df

    rng = np.random.RandomState(random_state)
    n = len(df)

    if "Class" in df.columns:
        fraud_mask = (df["Class"] == 1).values
        n_fraud = int(fraud_mask.sum())
        n_legit = n - n_fraud

        # Probabilities for Legitimate Transactions (Class 0)
        p_merch_legit = [0.30, 0.20, 0.20, 0.12, 0.10, 0.04, 0.01, 0.01, 0.02]
        p_city_legit  = [0.25, 0.22, 0.20, 0.12, 0.10, 0.05, 0.04, 0.01, 0.01]
        p_type_legit  = [0.45, 0.35, 0.15, 0.04, 0.01]

        # Probabilities for Fraudulent Transactions (Class 1)
        # Fraud leans heavily toward Online eCommerce, International Transfers, Electronics, Luxury Goods, Flagged/Proxy IPs
        p_merch_fraud = [0.02, 0.02, 0.03, 0.01, 0.30, 0.25, 0.20, 0.10, 0.07]
        p_city_fraud  = [0.08, 0.08, 0.06, 0.04, 0.02, 0.01, 0.01, 0.40, 0.30]
        p_type_fraud  = [0.05, 0.05, 0.55, 0.05, 0.30]

        merch_arr = np.empty(n, dtype=object)
        city_arr  = np.empty(n, dtype=object)
        type_arr  = np.empty(n, dtype=object)

        merch_arr[~fraud_mask] = rng.choice(MERCHANT_CATEGORIES, size=n_legit, p=p_merch_legit)
        merch_arr[fraud_mask]  = rng.choice(MERCHANT_CATEGORIES, size=n_fraud, p=p_merch_fraud)

        city_arr[~fraud_mask] = rng.choice(LOCATION_CITIES, size=n_legit, p=p_city_legit)
        city_arr[fraud_mask]  = rng.choice(LOCATION_CITIES, size=n_fraud, p=p_city_fraud)

        type_arr[~fraud_mask] = rng.choice(TRANSACTION_TYPES, size=n_legit, p=p_type_legit)
        type_arr[fraud_mask]  = rng.choice(TRANSACTION_TYPES, size=n_fraud, p=p_type_fraud)

        df["merchant_category"] = merch_arr
        df["location_city"] = city_arr
        df["transaction_type"] = type_arr
    else:
        # Default assignment for unlabeled input
        if "merchant_category" not in df.columns:
            df["merchant_category"] = "online_retail"
        if "location_city" not in df.columns:
            df["location_city"] = "Mumbai"
        if "transaction_type" not in df.columns:
            df["transaction_type"] = "online_ecommerce"

    return df


def load_data(filepath="data/creditcard.csv", add_categories=True):
    """
    Load dataset and optionally enrich with categorical attributes.
    Returns a pandas DataFrame.
    """
    if not os.path.exists(filepath):
        possible_paths = [
            filepath,
            os.path.join("..", filepath),
            os.path.join(os.path.dirname(os.path.dirname(__file__)), filepath),
        ]
        for p in possible_paths:
            if os.path.exists(p):
                filepath = p
                break

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")

    _safe_print(f"[INFO] Loading data from: {filepath}")
    df = pd.read_csv(filepath)

    if add_categories:
        df = add_categorical_features(df)
        _safe_print("[INFO] Added categorical features: merchant_category, location_city, transaction_type")

    _safe_print(f"[INFO] Dataset shape: {df.shape}")
    _safe_print(f"[INFO] Columns count: {len(df.columns)}")
    return df


def explore_data(df):
    """
    Print basic statistics and class distribution.
    """
    _safe_print("\n========== DATASET OVERVIEW ==========")
    _safe_print(df.head())
    _safe_print("\n---------- Data Types ----------")
    _safe_print(df.dtypes.value_counts())
    _safe_print("\n---------- Missing Values ----------")
    missing = df.isnull().sum().sum()
    _safe_print(f"Total missing values: {missing}")

    if "Class" in df.columns:
        _safe_print("\n---------- Class Distribution ----------")
        counts = df['Class'].value_counts()
        _safe_print(f"  Legitimate (0): {counts[0]:,} ({counts[0]/len(df)*100:.3f}%)")
        _safe_print(f"  Fraud      (1): {counts[1]:,} ({counts[1]/len(df)*100:.3f}%)")
        _safe_print(f"\n  Total Transactions: {len(df):,}")

    if "location_city" in df.columns:
        _safe_print("\n---------- Top Locations ----------")
        _safe_print(df["location_city"].value_counts().head(5).to_string())

    if "merchant_category" in df.columns:
        _safe_print("\n---------- Top Merchant Categories ----------")
        _safe_print(df["merchant_category"].value_counts().head(5).to_string())

    _safe_print("=" * 40)
    return df.shape


def get_default_encoder():
    """
    Returns a deterministic OneHotEncoder pre-fitted on all defined categories.
    Ensures identical 23 feature columns regardless of batch size or category presence.
    """
    encoder = OneHotEncoder(
        categories=[MERCHANT_CATEGORIES, LOCATION_CITIES, TRANSACTION_TYPES],
        handle_unknown='ignore',
        sparse_output=False
    )
    dummy_df = pd.DataFrame(
        [[MERCHANT_CATEGORIES[0], LOCATION_CITIES[0], TRANSACTION_TYPES[0]]],
        columns=CATEGORICAL_COLUMNS
    )
    encoder.fit(dummy_df)
    return encoder


def scale_and_encode_features(df, scaler_amount=None, scaler_time=None, encoder=None, fit=True):
    """
    Standardize Amount & Time with StandardScaler and One-Hot Encode
    categorical columns (merchant_category, location_city, transaction_type).
    """
    df = df.copy()

    # Ensure categorical columns exist
    df = add_categorical_features(df)

    # 1. Scale numeric features (Amount & Time)
    if fit:
        scaler_amount = StandardScaler()
        scaler_time = StandardScaler()
        scaled_amount = scaler_amount.fit_transform(df[['Amount']])
        scaled_time   = scaler_time.fit_transform(df[['Time']])
    else:
        if scaler_amount is None or scaler_time is None:
            raise ValueError("Pre-fitted scalers must be provided when fit=False")
        scaled_amount = scaler_amount.transform(df[['Amount']])
        scaled_time   = scaler_time.transform(df[['Time']])

    # 2. One-Hot Encode categorical features
    cat_cols = [c for c in CATEGORICAL_COLUMNS if c in df.columns]
    if fit:
        encoder = OneHotEncoder(
            categories=[MERCHANT_CATEGORIES, LOCATION_CITIES, TRANSACTION_TYPES],
            handle_unknown='ignore',
            sparse_output=False
        )
        encoded_arr = encoder.fit_transform(df[cat_cols])
    else:
        if encoder is None:
            encoder = get_default_encoder()
        encoded_arr = encoder.transform(df[cat_cols])

    encoded_feature_names = encoder.get_feature_names_out(cat_cols)
    encoded_df = pd.DataFrame(encoded_arr, columns=encoded_feature_names, index=df.index)

    # 3. Assemble final preprocessed DataFrame
    v_cols = [f"V{i}" for i in range(1, 29) if f"V{i}" in df.columns]
    processed_df = df[v_cols].copy()
    processed_df["scaled_amount"] = scaled_amount
    processed_df["scaled_time"]   = scaled_time

    # Add encoded categorical columns
    processed_df = pd.concat([processed_df, encoded_df], axis=1)

    # Re-attach target Class if present
    if "Class" in df.columns:
        processed_df["Class"] = df["Class"]

    _safe_print(f"[INFO] Features preprocessed: 2 scaled numerical, {len(v_cols)} PCA features, {len(encoded_feature_names)} encoded categorical features.")
    return processed_df, scaler_amount, scaler_time, encoder


def scale_features(df, scaler_amount=None, scaler_time=None, fit=True):
    """
    Backward-compatible wrapper for scale_and_encode_features.
    """
    processed_df, sc_amt, sc_tim, _ = scale_and_encode_features(
        df, scaler_amount=scaler_amount, scaler_time=scaler_time, fit=fit
    )
    return processed_df, sc_amt, sc_tim


def save_preprocessors(scaler_amount, scaler_time, encoder, save_dir="models/"):
    """
    Save StandardScaler and OneHotEncoder artifacts to disk.
    """
    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(scaler_amount, os.path.join(save_dir, "scaler_amount.pkl"))
    joblib.dump(scaler_time, os.path.join(save_dir, "scaler_time.pkl"))
    if encoder is not None:
        joblib.dump(encoder, os.path.join(save_dir, "encoder.pkl"))
    _safe_print(f"[INFO] Scalers and OneHotEncoder saved to '{save_dir}'")


def save_scalers(scaler_amount, scaler_time, save_dir="models/", encoder=None):
    """Backward compatible saving of scalers."""
    if encoder is None:
        encoder = get_default_encoder()
    save_preprocessors(scaler_amount, scaler_time, encoder, save_dir=save_dir)


def load_preprocessors(save_dir="models/"):
    """
    Load saved scalers and OneHotEncoder from disk.
    """
    path_amt = os.path.join(save_dir, "scaler_amount.pkl")
    path_tim = os.path.join(save_dir, "scaler_time.pkl")
    path_enc = os.path.join(save_dir, "encoder.pkl")

    if not (os.path.exists(path_amt) and os.path.exists(path_tim)):
        raise FileNotFoundError(f"Scalers not found in '{save_dir}'. Train first.")

    scaler_amount = joblib.load(path_amt)
    scaler_time = joblib.load(path_tim)
    encoder = joblib.load(path_enc) if os.path.exists(path_enc) else None

    _safe_print(f"[INFO] Preprocessors loaded from '{save_dir}' (Encoder loaded: {encoder is not None})")
    return scaler_amount, scaler_time, encoder


def load_scalers(save_dir="models/"):
    """Backward compatible loading of scalers."""
    sc_amt, sc_tim, _ = load_preprocessors(save_dir=save_dir)
    return sc_amt, sc_tim


def split_data(df, test_size=0.2, random_state=42):
    """
    Split data into train and test sets with stratification on Class.
    """
    X = df.drop('Class', axis=1)
    y = df['Class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    _safe_print(f"[INFO] Train size: {X_train.shape[0]:,} | Test size: {X_test.shape[0]:,}")
    return X_train, X_test, y_train, y_test


def apply_smote(X_train, y_train, random_state=42):
    """
    Apply SMOTE to balance the training dataset.
    Falls back gracefully to random oversampling if SMOTE is unavailable.
    """
    _safe_print("[INFO] Balancing training dataset...")
    _safe_print(f"  Before Balancing: Class 0 = {sum(y_train==0):,} | Class 1 = {sum(y_train==1):,}")

    if HAS_SMOTE:
        _safe_print("  [INFO] Generating synthetic fraud samples with SMOTE...", flush=True)
        smote = SMOTE(random_state=random_state)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    else:
        _safe_print("[WARNING] imbalanced-learn not installed. Using random oversampling fallback.")
        np.random.seed(random_state)
        fraud_idx = np.where(y_train == 1)[0]
        legit_idx = np.where(y_train == 0)[0]
        oversampled_fraud = np.random.choice(fraud_idx, size=len(legit_idx), replace=True)
        resampled_idx = np.concatenate([legit_idx, oversampled_fraud])
        np.random.shuffle(resampled_idx)
        if hasattr(X_train, 'iloc'):
            X_resampled = X_train.iloc[resampled_idx]
            y_resampled = y_train.iloc[resampled_idx]
        else:
            X_resampled = X_train[resampled_idx]
            y_resampled = y_train[resampled_idx]

    _safe_print(f"  After Balancing: Class 0 = {sum(y_resampled==0):,} | Class 1 = {sum(y_resampled==1):,}")
    return X_resampled, y_resampled


def preprocess_pipeline(filepath="data/creditcard.csv", test_size=0.2, use_smote=True, random_state=42, save_scalers_dir="models/"):
    """
    Full preprocessing pipeline:
    1. Load data & enrich with categorical features
    2. Explore data summary
    3. Scale features (Amount & Time) & One-Hot Encode categorical attributes
    4. Train/test split with stratification
    5. Apply SMOTE to training set
    Returns: X_train, X_test, y_train, y_test, scaler_amount, scaler_time, encoder
    """
    df = load_data(filepath, add_categories=True)
    explore_data(df)
    df_preprocessed, scaler_amount, scaler_time, encoder = scale_and_encode_features(df, fit=True)

    if save_scalers_dir:
        save_preprocessors(scaler_amount, scaler_time, encoder, save_scalers_dir)

    X_train, X_test, y_train, y_test = split_data(df_preprocessed, test_size=test_size, random_state=random_state)

    if use_smote:
        X_train, y_train = apply_smote(X_train, y_train, random_state=random_state)

    return X_train, X_test, y_train, y_test, scaler_amount, scaler_time, encoder


if __name__ == "__main__":
    print("[INFO] Running data preprocessing test...")
    X_train, X_test, y_train, y_test, sc_amt, sc_tim, enc = preprocess_pipeline()
    print("[INFO] Data preprocessing pipeline executed successfully!")
