"""
src/data_cleaning.py
─────────────────────
Handles all data cleaning steps:
  1. Drop non-feature columns (student_id, name)
  2. Type conversions (str → int/float)
  3. Binary encoding for Yes/No and Gender columns
  4. Label encoding for department and target label
  5. Outlier detection using IQR
"""

import pandas as pd
import numpy as np


# Mapping dictionaries — defined once, reusable everywhere
GENDER_MAP       = {"F": 0, "M": 1}
JOB_MAP          = {"No": 0, "Yes": 1}
DEPT_MAP         = {"CSE": 0, "ECE": 1, "EEE": 2, "IT": 3, "MECH": 4}
LABEL_MAP        = {"Healthy": 0, "Moderate": 1, "At Risk": 2, "Burnout": 3}
LABEL_MAP_INV    = {v: k for k, v in LABEL_MAP.items()}   # reverse: 0 → "Healthy"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline. Returns a cleaned, model-ready DataFrame.

    Steps applied:
        - Drop identifier columns
        - Encode categorical columns to integers
        - Validate numeric ranges
        - Report outliers (but don't drop — small dataset)
    """
    df = df.copy()

    # ── Step 1: Drop non-features ──────────────────────────────
    drop_cols = ["student_id", "name"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)
    print("✅ Step 1 — Dropped identifier columns: student_id, name")

    # ── Step 2: Type conversion ────────────────────────────────
    int_cols   = ["age", "year", "physical_activity_days",
                  "social_interaction_score", "num_backlogs",
                  "counseling_sessions", "family_stress_score",
                  "financial_stress_score", "burnout_score"]
    float_cols = ["daily_study_hours", "sleep_hours", "screen_time_hours",
                  "assignment_completion_rate", "attendance_percent", "cgpa"]

    for col in int_cols:
        if col in df.columns:
            df[col] = df[col].astype(int)
    for col in float_cols:
        if col in df.columns:
            df[col] = df[col].astype(float)
    print("✅ Step 2 — Converted column types (str → int/float)")

    # ── Step 3: Encode binary categories ──────────────────────
    if "gender" in df.columns:
        df["gender"] = df["gender"].map(GENDER_MAP)
    if "part_time_job" in df.columns:
        df["part_time_job"] = df["part_time_job"].map(JOB_MAP)
    print("✅ Step 3 — Encoded gender (M/F → 1/0) and part_time_job (Yes/No → 1/0)")

    # ── Step 4: Encode department ──────────────────────────────
    if "department" in df.columns:
        df["department"] = df["department"].map(DEPT_MAP)
    print("✅ Step 4 — Encoded department (CSE/ECE/… → 0/1/…)")

    # ── Step 5: Encode target label ────────────────────────────
    if "mental_wellness_label" in df.columns:
        df["mental_wellness_label"] = df["mental_wellness_label"].map(LABEL_MAP)
    print("✅ Step 5 — Encoded mental_wellness_label (Healthy→0 … Burnout→3)")

    # ── Step 6: Outlier report (IQR method) ───────────────────
    print("\n📊 Outlier Check (IQR method):")
    numeric_df = df.select_dtypes(include=[np.number])
    total_outliers = 0
    for col in numeric_df.columns:
        Q1, Q3 = numeric_df[col].quantile(0.25), numeric_df[col].quantile(0.75)
        IQR    = Q3 - Q1
        lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        n_out  = ((numeric_df[col] < lower) | (numeric_df[col] > upper)).sum()
        if n_out > 0:
            print(f"   ⚠️  {col}: {n_out} outlier(s)  [valid range: {lower:.1f}–{upper:.1f}]")
            total_outliers += n_out
    if total_outliers == 0:
        print("   ✅ No outliers detected in any column.")

    print(f"\n✅ Cleaning complete — shape: {df.shape}")
    return df


def get_X_y(df: pd.DataFrame):
    """
    Split cleaned DataFrame into features (X) and target (y).

    Returns:
        X (pd.DataFrame): All feature columns
        y (pd.Series):    mental_wellness_label (encoded 0–3)
    """
    target = "mental_wellness_label"
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


if __name__ == "__main__":
    from data_loader import load_data
    df_raw  = load_data()
    df_clean = clean_data(df_raw)
    X, y     = get_X_y(df_clean)
    print(f"\nFeatures shape : {X.shape}")
    print(f"Target shape   : {y.shape}")
    print(f"Feature columns:\n{list(X.columns)}")
