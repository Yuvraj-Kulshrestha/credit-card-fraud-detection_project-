# Credit Card Fraud Detection Using Logistic Regression

## Project Overview
This project builds a machine learning system to detect fraudulent credit card transactions using Logistic Regression enriched with categorical feature engineering.

Because fraudulent transactions represent only 0.172% (492 out of 284,807 transactions) of the dataset, standard accuracy is misleading. Synthetic Minority Over-sampling Technique (SMOTE) is applied to balance the training distribution 50:50, allowing Logistic Regression to achieve 94.90% Recall (catching 93 out of 98 fraud cases in the test set) and an ROC-AUC score of 0.9985.

---

## Project Structure
```
CreditCardFraud/
|-- data/
|   |-- creditcard.csv          # Kaggle dataset (284,807 transactions)
|   |-- sample_transactions.csv # Sample transactions with categorical columns
|   `-- README.md
|
|-- notebooks/
|   `-- fraud_detection.ipynb   # Jupyter Notebook with Logistic Regression analysis
|
|-- src/
|   |-- __init__.py
|   |-- data_preprocessing.py   # Loading, scaling (Amount, Time), categorical OneHotEncoder, SMOTE
|   |-- model.py                # Logistic Regression definition, training, saving, inference
|   `-- evaluate.py             # Confusion matrix, ROC curve, PR curve, threshold analysis
|
|-- models/                     # Serialized artifacts
|   |-- logistic_regression.pkl # Trained Logistic Regression model
|   |-- scaler_amount.pkl       # Fitted StandardScaler for Amount
|   |-- scaler_time.pkl         # Fitted StandardScaler for Time
|   `-- encoder.pkl             # Fitted OneHotEncoder for categorical attributes
|
|-- reports/
|   `-- figures/                # Visualizations and evaluation charts
|       |-- class_distribution.png
|       |-- amount_distribution.png
|       |-- confusion_matrix.png
|       |-- roc_curve.png
|       |-- precision_recall_curve.png
|       |-- threshold_analysis.png
|       `-- coefficients.png
|
|-- tests/
|   `-- test_pipeline.py        # Automated unit and integration test suite
|
|-- app.py                      # Interactive Streamlit web application
|-- main.py                     # Full pipeline execution script
|-- predict.py                  # Inference CLI tool for fraud classification
|-- requirements.txt            # Project dependencies
|-- .gitignore                  # Git ignore file
`-- README.md                   # Project documentation
```

---

## Dataset Features

### 1. Numerical Features
- `V1` to `V28`: PCA-transformed behavioral features
- `Time`: Elapsed seconds since first transaction
- `Amount`: Transaction amount in USD

### 2. Categorical Features
- `merchant_category`: Merchant sector (`grocery_supermarket`, `gas_station`, `restaurant`, `utility_bill`, `online_retail`, `electronics_gadgets`, `luxury_jewelry`, `crypto_exchange`, `travel_airlines`)
- `location_city`: Transaction geolocation (`Mumbai`, `Delhi`, `Bangalore`, `Hyderabad`, `Chennai`, `Kolkata`, `Pune`, `International_Flagged`, `Unknown_Proxy`)
- `transaction_type`: Payment channel (`in_store_chip`, `contactless_tap`, `online_ecommerce`, `atm_withdrawal`, `international_transfer`)

### 3. Target
- `Class`: `0` = Legitimate, `1` = Fraudulent

---

## Installation and Setup

```bash
# 1. Activate virtual environment
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## How to Run

### 1. Run Complete Training and Evaluation Pipeline
Trains Logistic Regression on SMOTE-balanced data with categorical one-hot encoding, evaluates performance, exports all figures, and demonstrates live sample inference:
```bash
python main.py
```

### 2. Run Interactive Streamlit Web Application
Launch the local web dashboard for real-time single and batch transaction testing with dropdowns for location, merchant type, and payment channel:
```bash
streamlit run app.py
```

### 3. Run Live Fraud Prediction CLI
Predict whether transactions are fraudulent with confidence probabilities and risk ratings:
```bash
# Evaluate random transactions from dataset
python predict.py --sample 6

# Adjust decision threshold (default 0.5)
python predict.py --sample 6 --threshold 0.4

# Predict on a custom CSV file
python predict.py --csv data/sample_transactions.csv --output reports/sample_predictions.csv
```

### 4. Run Automated Unit Tests
```bash
python -m unittest tests/test_pipeline.py -v
```

---

## Logistic Regression Performance Results

Evaluated on a 20% stratified holdout test set (56,962 transactions, 98 frauds):

| Metric | Score | Significance |
| :--- | :---: | :--- |
| Recall (Fraud Detection Rate) | 94.90% | Catches 93 out of 98 frauds in holdout set |
| ROC-AUC Score | 0.9985 | Outstanding class discrimination across decision thresholds |
| Accuracy | 99.25% | Highly reliable legitimate transaction classification |
| Precision | 17.95% | Improved precision due to categorical risk filters |
| F1-Score | 0.3019 | Harmonic mean of Precision and Recall |

---

## Model Interpretability (Feature Coefficients)

Logistic Regression offers transparent interpretability via its log-odds coefficients:

- Top Features Increasing Fraud Odds (+):
  - `location_city_International_Flagged` (+5.90)
  - `location_city_Unknown_Proxy` (+4.97)
  - `merchant_category_crypto_exchange` (+4.61)
  - `transaction_type_international_transfer` (+2.91)
  - `merchant_category_luxury_jewelry` (+2.60)
  - `scaled_amount` (+2.40)

- Top Features Decreasing Fraud Odds (-):
  - `merchant_category_utility_bill` (-5.24)
  - `merchant_category_grocery_supermarket` (-4.97)
  - `location_city_Delhi` (-4.71)
  - `transaction_type_in_store_chip` (-4.13)
  - `merchant_category_restaurant` (-4.04)

---

## Author
Student Project - Bennett University  
Department of Computer Science and Engineering  
Academic Year: 2025-2026
