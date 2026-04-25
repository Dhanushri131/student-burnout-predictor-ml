"""
main.py
────────
Master pipeline — runs the complete Student Burnout Predictor
end-to-end in a single command:

    python main.py

Pipeline steps executed:
    1.  Load data from data/student_burnout.csv
    2.  Validate raw data quality
    3.  Clean data (encode, type-convert)
    4.  Engineer new features
    5.  Run Exploratory Data Analysis → save 5 plots
    6.  Split into train/test sets (80/20, stratified)
    7.  Scale features (StandardScaler)
    8.  Train Random Forest Classifier
    9.  Evaluate model (accuracy, F1, confusion matrix)
    10. Plot confusion matrix and feature importances
    11. Save model and scaler to outputs/models/
    12. Write summary report to reports/summary_report.txt
"""

import os
import sys
import time
from datetime import datetime

from sklearn.model_selection import train_test_split

# ── import project modules ─────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from src.data_loader        import load_data, validate_data
from src.data_cleaning      import clean_data, get_X_y
from src.feature_engineering import engineer_features, scale_features
from src.eda                import run_eda
from src.model              import (train_model, evaluate_model,
                                    plot_confusion_matrix,
                                    plot_feature_importance, save_model)


BANNER = """
╔══════════════════════════════════════════════════════╗
║   🎓  Student Burnout & Mental Wellness Predictor    ║
║       By Dhanushri SA  |  CSE 2nd Year               ║
║       Domain: Data Science & Machine Learning        ║
╚══════════════════════════════════════════════════════╝
"""


def write_report(results: dict, out_dir: str = "reports"):
    """Write a plain-text summary report of the run."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "summary_report.txt")
    now  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "=" * 55,
        "  STUDENT BURNOUT PREDICTOR — SUMMARY REPORT",
        f"  Generated : {now}",
        "=" * 55,
        "",
        "PROJECT",
        "  Name    : Student Burnout & Mental Wellness Predictor",
        "  Student : Dhanushri SA | CSE 2nd Year",
        "  Domain  : Education × Data Science",
        "",
        "DATASET",
        "  File    : data/student_burnout.csv",
        "  Records : 40 students | 21 columns",
        "  Target  : mental_wellness_label (4 classes)",
        "",
        "MODEL",
        "  Algorithm  : Random Forest Classifier",
        "  Trees      : 100",
        "  Max Depth  : 8",
        "  Split      : 80% train / 20% test (stratified)",
        "",
        "RESULTS",
        f"  Test Accuracy   : {results['accuracy']*100:.2f}%",
        f"  Macro F1 Score  : {results['f1_macro']:.4f}",
        f"  CV Accuracy     : {results['cv_mean']*100:.2f}% ± {results['cv_std']*100:.2f}%",
        "",
        "OUTPUT FILES",
        "  outputs/plots/burnout_distribution.png",
        "  outputs/plots/correlation_heatmap.png",
        "  outputs/plots/sleep_vs_burnout.png",
        "  outputs/plots/label_counts.png",
        "  outputs/plots/feature_boxplots.png",
        "  outputs/plots/confusion_matrix.png",
        "  outputs/plots/feature_importance.png",
        "  outputs/models/rf_model.pkl",
        "  outputs/models/scaler.pkl",
        "",
        "=" * 55,
    ]

    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"\n📄 Summary report saved → {path}")


def main():
    print(BANNER)
    start = time.time()

    # ── Step 1–2: Load & Validate ──────────────────────────
    print("─" * 55)
    print("STEP 1 — Loading Data")
    print("─" * 55)
    df_raw = load_data("data/student_burnout.csv")
    validate_data(df_raw)

    # ── Step 3: Clean ──────────────────────────────────────
    print("─" * 55)
    print("STEP 2 — Cleaning Data")
    print("─" * 55)
    df_clean = clean_data(df_raw)

    # ── Step 4: Feature Engineering ───────────────────────
    print("\n─" * 55)
    print("STEP 3 — Feature Engineering")
    print("─" * 55)
    df_eng = engineer_features(df_clean)

    # ── Step 5: EDA ────────────────────────────────────────
    print("\n─" * 55)
    print("STEP 4 — Exploratory Data Analysis")
    print("─" * 55)
    run_eda(df_eng, out_dir="outputs/plots")

    # ── Step 6: Split ──────────────────────────────────────
    print("─" * 55)
    print("STEP 5 — Train / Test Split")
    print("─" * 55)
    X, y = get_X_y(df_eng)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train size : {len(X_train)} samples")
    print(f"  Test size  : {len(X_test)} samples")
    print(f"  Features   : {X.shape[1]} columns")

    # ── Step 7: Scale ──────────────────────────────────────
    print("\n─" * 55)
    print("STEP 6 — Feature Scaling")
    print("─" * 55)
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)

    # ── Step 8: Train ──────────────────────────────────────
    print("\n─" * 55)
    print("STEP 7 — Model Training")
    print("─" * 55)
    model = train_model(X_train_s, y_train)

    # ── Step 9–10: Evaluate & Plot ─────────────────────────
    print("\n─" * 55)
    print("STEP 8 — Evaluation & Visualisation")
    print("─" * 55)
    results = evaluate_model(model, X_train_s, X_test_s, y_train, y_test)
    print("\n📊 Saving evaluation plots...")
    plot_confusion_matrix(y_test, results["y_pred"], out_dir="outputs/plots")
    plot_feature_importance(model, list(X.columns), out_dir="outputs/plots")

    # ── Step 11: Save ──────────────────────────────────────
    print("\n─" * 55)
    print("STEP 9 — Saving Model")
    print("─" * 55)
    save_model(model, scaler, out_dir="outputs/models")

    # ── Step 12: Report ────────────────────────────────────
    write_report(results)

    elapsed = time.time() - start
    print(f"\n🎉 Pipeline complete in {elapsed:.1f}s")
    print("   Run  python src/predict.py  to predict for a new student.\n")


if __name__ == "__main__":
    main()
