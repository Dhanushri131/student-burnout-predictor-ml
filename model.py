"""
src/model.py
─────────────
Trains a Random Forest Classifier to predict student wellness label.
Evaluates the model with accuracy, F1 score, confusion matrix, and
feature importance. Saves the trained model to outputs/models/.

Workflow:
    1. Train/test split (80/20, stratified)
    2. Train Random Forest (100 trees)
    3. Evaluate — accuracy, classification report, confusion matrix
    4. Plot feature importance
    5. Save model with joblib
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, f1_score,
    classification_report, confusion_matrix
)

LABEL_NAMES  = {0: "Healthy", 1: "Moderate", 2: "At Risk", 3: "Burnout"}
LABEL_COLORS = ["#059669", "#0284C7", "#D97706", "#DC2626"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
})


def train_model(X_train, y_train) -> RandomForestClassifier:
    """
    Train a Random Forest Classifier.

    Hyperparameters chosen:
        n_estimators=100  — 100 trees; good balance of speed vs accuracy
        max_depth=8       — prevents overfitting on small dataset
        min_samples_leaf=2— each leaf must have ≥2 samples
        class_weight=balanced — handles slight class imbalance
        random_state=42   — reproducibility

    Returns:
        Fitted RandomForestClassifier
    """
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1       # use all CPU cores
    )
    model.fit(X_train, y_train)
    print("✅ Model trained: RandomForestClassifier(n_estimators=100, max_depth=8)")
    return model


def evaluate_model(model, X_train, X_test, y_train, y_test) -> dict:
    """
    Full evaluation suite.

    Returns:
        dict with accuracy, f1_macro, cv_mean, cv_std
    """
    y_pred = model.predict(X_test)

    acc      = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    cv_scores= cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")

    print("\n" + "=" * 55)
    print("  MODEL EVALUATION RESULTS")
    print("=" * 55)
    print(f"  Test Accuracy        : {acc*100:.2f}%")
    print(f"  Macro F1 Score       : {f1_macro:.4f}")
    print(f"  5-Fold CV Accuracy   : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    print("\n  Classification Report:")
    target_names = [LABEL_NAMES[i] for i in sorted(LABEL_NAMES)]
    print(classification_report(y_test, y_pred, target_names=target_names))
    print("=" * 55)

    return {
        "accuracy":  acc,
        "f1_macro":  f1_macro,
        "cv_mean":   cv_scores.mean(),
        "cv_std":    cv_scores.std(),
        "y_pred":    y_pred
    }


def plot_confusion_matrix(y_test, y_pred, out_dir: str = "outputs/plots"):
    os.makedirs(out_dir, exist_ok=True)
    cm     = confusion_matrix(y_test, y_pred)
    labels = [LABEL_NAMES[i] for i in sorted(LABEL_NAMES)]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels,
                linewidths=0.5, ax=ax, cbar=False)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    path = os.path.join(out_dir, "confusion_matrix.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"   💾 Saved: {path}")


def plot_feature_importance(model, feature_names, out_dir: str = "outputs/plots"):
    os.makedirs(out_dir, exist_ok=True)
    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1][:12]   # top 12

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(
        [feature_names[i] for i in reversed(indices)],
        [importances[i]   for i in reversed(indices)],
        color="#4F46E5", alpha=0.85, edgecolor="white"
    )
    ax.set_title("Top Feature Importances (Random Forest)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Importance Score", fontsize=11)
    ax.set_facecolor("#F8FAFC")
    plt.tight_layout()
    path = os.path.join(out_dir, "feature_importance.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"   💾 Saved: {path}")


def save_model(model, scaler, out_dir: str = "outputs/models"):
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(model,  os.path.join(out_dir, "rf_model.pkl"))
    joblib.dump(scaler, os.path.join(out_dir, "scaler.pkl"))
    print(f"✅ Model saved → {out_dir}/rf_model.pkl")
    print(f"✅ Scaler saved → {out_dir}/scaler.pkl")


def load_model(model_dir: str = "outputs/models"):
    model  = joblib.load(os.path.join(model_dir, "rf_model.pkl"))
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    return model, scaler


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.data_loader import load_data
    from src.data_cleaning import clean_data, get_X_y
    from src.feature_engineering import engineer_features, scale_features

    df       = engineer_features(clean_data(load_data()))
    X, y     = get_X_y(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)

    model   = train_model(X_train_s, y_train)
    results = evaluate_model(model, X_train_s, X_test_s, y_train, y_test)
    plot_confusion_matrix(y_test, results["y_pred"])
    plot_feature_importance(model, list(X.columns))
    save_model(model, scaler)
