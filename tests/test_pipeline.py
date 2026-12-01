"""
test_pipeline.py
----------------
Unit and integration tests for the Logistic Regression Credit Card Fraud Detection pipeline.
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocessing import (
    scale_features, split_data, apply_smote, save_scalers, load_scalers,
    add_categorical_features, scale_and_encode_features, save_preprocessors, load_preprocessors
)
from src.model import (
    get_model, train_model, save_model, load_model, predict_transaction,
    get_feature_coefficients
)
from src.evaluate import (
    get_metrics, plot_confusion_matrix, plot_roc_curve,
    plot_precision_recall_curve, plot_coefficients, plot_threshold_analysis
)
from predict import predict_from_csv


class TestFraudDetectionPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Create synthetic credit card dataset for fast deterministic unit tests."""
        np.random.seed(42)
        n_samples = 200
        n_features = 28

        v_features = {f"V{i}": np.random.randn(n_samples) for i in range(1, n_features + 1)}
        v_features["Time"] = np.random.uniform(0, 172800, n_samples)
        v_features["Amount"] = np.random.exponential(88.0, n_samples)

        classes = np.zeros(n_samples, dtype=int)
        classes[:10] = 1
        np.random.shuffle(classes)
        v_features["Class"] = classes

        cls.df = pd.DataFrame(v_features)
        cls.test_dir = "tests/test_artifacts"
        os.makedirs(cls.test_dir, exist_ok=True)

    def test_01_feature_scaling_and_scalers(self):
        df_scaled, sc_amt, sc_tim = scale_features(self.df, fit=True)
        self.assertNotIn("Amount", df_scaled.columns)
        self.assertNotIn("Time", df_scaled.columns)
        self.assertIn("scaled_amount", df_scaled.columns)
        self.assertIn("scaled_time", df_scaled.columns)

        save_scalers(sc_amt, sc_tim, save_dir=self.test_dir)
        loaded_amt, loaded_tim = load_scalers(save_dir=self.test_dir)
        self.assertIsNotNone(loaded_amt)
        self.assertIsNotNone(loaded_tim)

    def test_02_train_test_split(self):
        df_scaled, _, _ = scale_features(self.df, fit=True)
        X_train, X_test, y_train, y_test = split_data(df_scaled, test_size=0.2, random_state=42)
        self.assertEqual(len(X_train), 160)
        self.assertEqual(len(X_test), 40)

    def test_03_smote_balancing(self):
        df_scaled, _, _ = scale_features(self.df, fit=True)
        X_train, _, y_train, _ = split_data(df_scaled, test_size=0.2, random_state=42)
        X_res, y_res = apply_smote(X_train, y_train, random_state=42)
        counts = pd.Series(y_res).value_counts()
        self.assertEqual(counts[0], counts[1])

    def test_04_logistic_regression_training_and_saving(self):
        df_scaled, _, _ = scale_features(self.df, fit=True)
        X_train, X_test, y_train, y_test = split_data(df_scaled, test_size=0.2, random_state=42)
        X_res, y_res = apply_smote(X_train, y_train, random_state=42)

        model = get_model()
        trained = train_model(model, X_res, y_res, model_name="Logistic Regression")

        saved_path = save_model(trained, "logistic_regression", save_dir=self.test_dir)
        self.assertTrue(os.path.exists(saved_path))

        loaded = load_model("logistic_regression", save_dir=self.test_dir)
        self.assertIsNotNone(loaded)

        coef_df = get_feature_coefficients(loaded, X_train.columns.tolist())
        self.assertIsNotNone(coef_df)
        self.assertEqual(len(coef_df), len(X_train.columns))

    def test_05_evaluation_metrics_and_plots(self):
        df_scaled, _, _ = scale_features(self.df, fit=True)
        X_train, X_test, y_train, y_test = split_data(df_scaled, test_size=0.2, random_state=42)
        X_res, y_res = apply_smote(X_train, y_train, random_state=42)

        model = get_model()
        train_model(model, X_res, y_res)

        metrics = get_metrics(model, X_test, y_test, "Logistic Regression")
        self.assertIn("Accuracy", metrics)
        self.assertIn("Recall", metrics)
        self.assertIn("F1-Score", metrics)
        self.assertIn("ROC-AUC", metrics)

        # Plot functions test
        plot_confusion_matrix(model, X_test, y_test, show=False)
        plot_roc_curve(model, X_test, y_test, show=False)
        plot_precision_recall_curve(model, X_test, y_test, show=False)
        plot_threshold_analysis(model, X_test, y_test, show=False)

    def test_06_inference_and_risk_scoring(self):
        df_scaled, _, _ = scale_features(self.df, fit=True)
        X_train, X_test, y_train, y_test = split_data(df_scaled, test_size=0.2, random_state=42)
        X_res, y_res = apply_smote(X_train, y_train, random_state=42)

        model = get_model()
        train_model(model, X_res, y_res)

        preds = predict_transaction(model, X_test.head(5))
        self.assertEqual(len(preds), 5)
        for p in preds:
            self.assertIn("is_fraud", p)
            self.assertIn("fraud_probability", p)
            self.assertIn("risk_level", p)

    def test_07_batch_csv_prediction(self):
        df_scaled, sc_amt, sc_tim, enc = scale_and_encode_features(self.df, fit=True)
        save_preprocessors(sc_amt, sc_tim, enc, save_dir=self.test_dir)

        model = get_model()
        trained = train_model(model, df_scaled.drop("Class", axis=1), self.df["Class"])
        save_model(trained, "logistic_regression", save_dir=self.test_dir)

        csv_input = os.path.join(self.test_dir, "sample_input.csv")
        csv_output = os.path.join(self.test_dir, "sample_output.csv")
        self.df.head(10).to_csv(csv_input, index=False)

        res_df = predict_from_csv(csv_input, output_csv=csv_output, models_dir=self.test_dir)
        self.assertEqual(len(res_df), 10)
        self.assertIn("is_fraud", res_df.columns)
        self.assertIn("fraud_probability", res_df.columns)
        self.assertTrue(os.path.exists(csv_output))

    def test_08_categorical_enrichment_and_encoding(self):
        enriched = add_categorical_features(self.df)
        self.assertIn("merchant_category", enriched.columns)
        self.assertIn("location_city", enriched.columns)
        self.assertIn("transaction_type", enriched.columns)

        processed_df, sc_amt, sc_tim, enc = scale_and_encode_features(enriched, fit=True)
        self.assertIsNotNone(enc)
        save_preprocessors(sc_amt, sc_tim, enc, save_dir=self.test_dir)

        loaded_amt, loaded_tim, loaded_enc = load_preprocessors(save_dir=self.test_dir)
        self.assertIsNotNone(loaded_enc)
        self.assertTrue(any("merchant_category_" in col for col in processed_df.columns))
        self.assertTrue(any("location_city_" in col for col in processed_df.columns))
        self.assertTrue(any("transaction_type_" in col for col in processed_df.columns))

    @classmethod
    def tearDownClass(cls):
        import shutil
        if os.path.exists(cls.test_dir):
            shutil.rmtree(cls.test_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
