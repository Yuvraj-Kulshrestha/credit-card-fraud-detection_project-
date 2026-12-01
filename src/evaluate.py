"""
evaluate.py
-----------
Comprehensive evaluation suite for Logistic Regression Fraud Detection.
Includes:
  - Confusion Matrix Heatmap
  - Receiver Operating Characteristic (ROC) Curve
  - Precision-Recall Curve
  - Optimal Threshold Analysis
  - Logistic Regression Feature Coefficients Chart
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve,
    average_precision_score
)

FIGURES_DIR = "reports/figures/"
os.makedirs(FIGURES_DIR, exist_ok=True)


def get_metrics(model, X_test, y_test, model_name="Logistic Regression", threshold=0.5):
    """
    Calculate and print all evaluation metrics for Logistic Regression.
    """
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)
    else:
        y_pred = model.predict(X_test)
        y_prob = None

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_prob) if y_prob is not None else None

    print(f"\n{'='*55}")
    print(f"  {model_name} (Threshold = {threshold}) - Evaluation Results")
    print(f"{'='*55}")
    print(f"  Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  Precision : {prec:.4f} ({prec*100:.2f}%)")
    print(f"  Recall    : {rec:.4f} ({rec*100:.2f}%)  [Fraud Caught]")
    print(f"  F1-Score  : {f1:.4f}")
    if auc is not None:
        print(f"  ROC-AUC   : {auc:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Legitimate (0)', 'Fraud (1)'], zero_division=0)}")

    return {
        "Model": model_name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "ROC-AUC": round(auc, 4) if auc is not None else np.nan
    }


def evaluate_all_models(trained_models, X_test, y_test):
    """
    Evaluate trained models and return DataFrame.
    """
    results = []
    for name, model in trained_models.items():
        metrics = get_metrics(model, X_test, y_test, name)
        results.append(metrics)

    results_df = pd.DataFrame(results).set_index("Model")
    return results_df


def plot_confusion_matrix(model, X_test, y_test, model_name="Logistic Regression", show=False):
    """
    Plot and save confusion matrix heatmap.
    """
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Legitimate (0)', 'Fraud (1)'],
        yticklabels=['Legitimate (0)', 'Fraud (1)']
    )
    plt.title(f'Confusion Matrix - {model_name}', fontsize=13, fontweight='bold')
    plt.ylabel('Actual Label', fontsize=11)
    plt.xlabel('Predicted Label', fontsize=11)
    plt.tight_layout()

    fname = os.path.join(FIGURES_DIR, "confusion_matrix.png")
    plt.savefig(fname, dpi=150)
    if show:
        plt.show()
    plt.close()
    print(f"[INFO] Saved: {fname}")


def plot_all_confusion_matrices(trained_models, X_test, y_test, show=False):
    """
    Plots confusion matrix.
    """
    first_model = list(trained_models.values())[0]
    name = list(trained_models.keys())[0]
    plot_confusion_matrix(first_model, X_test, y_test, model_name=name, show=show)


def plot_roc_curve(model, X_test, y_test, model_name="Logistic Regression", show=False):
    """
    Plot ROC Curve with AUC score.
    """
    plt.figure(figsize=(8, 6))

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, color='#2980b9', lw=2.5, label=f'{model_name} (AUC = {auc:.4f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Chance (AUC = 0.5)')
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    plt.ylabel('True Positive Rate (Recall)', fontsize=12)
    plt.title(f'ROC Curve - {model_name}', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    fname = os.path.join(FIGURES_DIR, "roc_curve.png")
    plt.savefig(fname, dpi=150)
    if show:
        plt.show()
    plt.close()
    print(f"[INFO] Saved: {fname}")


def plot_roc_curves(trained_models, X_test, y_test, show=False):
    first_model = list(trained_models.values())[0]
    name = list(trained_models.keys())[0]
    plot_roc_curve(first_model, X_test, y_test, model_name=name, show=show)


def plot_precision_recall_curve(model, X_test, y_test, model_name="Logistic Regression", show=False):
    """
    Plot Precision-Recall Curve for imbalanced fraud data.
    """
    if not hasattr(model, "predict_proba"):
        return

    y_prob = model.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    avg_prec = average_precision_score(y_test, y_prob)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='#e67e22', lw=2.5, label=f'Avg Precision = {avg_prec:.4f}')
    plt.xlabel('Recall (Fraud Detection Rate)', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(f'Precision-Recall Curve - {model_name}', fontsize=14, fontweight='bold')
    plt.legend(loc='upper right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    fname = os.path.join(FIGURES_DIR, "precision_recall_curve.png")
    plt.savefig(fname, dpi=150)
    if show:
        plt.show()
    plt.close()
    print(f"[INFO] Saved: {fname}")


def plot_coefficients(coef_df, top_n=15, show=False):
    """
    Horizontal bar chart showing the strongest Logistic Regression weights.
    """
    top = coef_df.head(top_n).copy()
    top = top.sort_values('Coefficient')

    colors = ['#e74c3c' if c > 0 else '#27ae60' for c in top['Coefficient']]

    plt.figure(figsize=(9, 6))
    plt.barh(top['Feature'], top['Coefficient'], color=colors, edgecolor='black')
    plt.axvline(0, color='black', lw=0.8)
    plt.title(f'Top {top_n} Logistic Regression Feature Coefficients', fontsize=13, fontweight='bold')
    plt.xlabel('Log-Odds Coefficient (Red = Increases Fraud Risk, Green = Decreases)', fontsize=11)
    plt.tight_layout()

    fname = os.path.join(FIGURES_DIR, "coefficients.png")
    plt.savefig(fname, dpi=150)
    if show:
        plt.show()
    plt.close()
    print(f"[INFO] Saved: {fname}")


def plot_threshold_analysis(model, X_test, y_test, show=False):
    """
    Shows how Precision, Recall, and F1 change across decision thresholds.
    """
    if not hasattr(model, "predict_proba"):
        return

    probs = model.predict_proba(X_test)[:, 1]
    thresholds = np.linspace(0.05, 0.95, 30)

    precs, recs, f1s = [], [], []
    for t in thresholds:
        preds = (probs >= t).astype(int)
        precs.append(precision_score(y_test, preds, zero_division=0))
        recs.append(recall_score(y_test, preds, zero_division=0))
        f1s.append(f1_score(y_test, preds, zero_division=0))

    plt.figure(figsize=(9, 6))
    plt.plot(thresholds, precs, label='Precision', color='#2ecc71', lw=2)
    plt.plot(thresholds, recs, label='Recall', color='#e74c3c', lw=2)
    plt.plot(thresholds, f1s, label='F1-Score', color='#3498db', lw=2)
    plt.axvline(0.5, color='gray', linestyle='--', label='Default Threshold (0.5)')

    plt.title('Threshold vs. Performance Metrics (Logistic Regression)', fontsize=14, fontweight='bold')
    plt.xlabel('Decision Threshold', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    fname = os.path.join(FIGURES_DIR, "threshold_analysis.png")
    plt.savefig(fname, dpi=150)
    if show:
        plt.show()
    plt.close()
    print(f"[INFO] Saved: {fname}")


def plot_metrics_comparison(results_df, show=False):
    """Plot metrics bar chart for Logistic Regression."""
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    df_plot = results_df[[m for m in metrics if m in results_df.columns]].apply(pd.to_numeric, errors='coerce')

    ax = df_plot.plot(kind='bar', figsize=(8, 5), colormap='Blues', edgecolor='black', width=0.4)
    plt.title('Logistic Regression Performance Metrics', fontsize=13, fontweight='bold')
    plt.ylabel('Score', fontsize=11)
    plt.xlabel('')
    plt.xticks(rotation=0)
    plt.ylim(0.0, 1.05)
    plt.legend(loc='lower right')
    plt.grid(axis='y', alpha=0.3)

    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', fontsize=8, padding=2)

    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR, "metrics_summary.png")
    plt.savefig(fname, dpi=150)
    if show:
        plt.show()
    plt.close()
    print(f"[INFO] Saved: {fname}")


def plot_class_distribution(df, show=False):
    """Plot class distribution (before SMOTE)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    counts = df['Class'].value_counts()
    axes[0].bar(['Legitimate (0)', 'Fraud (1)'], counts.values,
                color=['#2ecc71', '#e74c3c'], edgecolor='black')
    axes[0].set_title('Class Distribution (Count)', fontweight='bold')
    axes[0].set_ylabel('Number of Transactions')
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 500, f"{v:,}", ha='center', fontweight='bold')

    axes[1].pie(
        counts.values,
        labels=[f'Legitimate\n({counts[0]:,})', f'Fraud\n({counts[1]:,})'],
        colors=['#2ecc71', '#e74c3c'],
        autopct='%1.3f%%',
        startangle=90,
        explode=(0, 0.15)
    )
    axes[1].set_title('Class Distribution (Percentage)', fontweight='bold')

    plt.suptitle('Credit Card Transaction Class Distribution', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR, "class_distribution.png")
    plt.savefig(fname, dpi=150)
    if show:
        plt.show()
    plt.close()
    print(f"[INFO] Saved: {fname}")


def plot_amount_distribution(df, show=False):
    """Plot transaction amount distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    legit = df[df['Class'] == 0]['Amount']
    fraud = df[df['Class'] == 1]['Amount']

    axes[0].hist(legit, bins=60, color='#2ecc71', edgecolor='black', alpha=0.7)
    axes[0].set_title('Amount Distribution - Legitimate', fontweight='bold')
    axes[0].set_xlabel('Amount ($)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_xlim(0, 3000)

    axes[1].hist(fraud, bins=40, color='#e74c3c', edgecolor='black', alpha=0.7)
    axes[1].set_title('Amount Distribution - Fraud', fontweight='bold')
    axes[1].set_xlabel('Amount ($)')
    axes[1].set_ylabel('Frequency')

    plt.suptitle('Transaction Amount: Fraud vs Legitimate', fontsize=13, fontweight='bold')
    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR, "amount_distribution.png")
    plt.savefig(fname, dpi=150)
    if show:
        plt.show()
    plt.close()
    print(f"[INFO] Saved: {fname}")
