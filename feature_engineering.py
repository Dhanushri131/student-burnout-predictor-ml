"""
src/feature_engineering.py
───────────────────────────
Creates new derived features that help the ML model
detect burnout patterns that raw columns miss.

Derived Features:
    1. sleep_deficit        — How many hours short of 7-hour ideal
    2. study_sleep_ratio    — Study intensity relative to recovery time
    3. stress_index         — Combined family + financial stress
    4. academic_health      — CGPA × attendance × completion rate (composite)
    5. isolation_flag       — 1 if student has very low social interaction (≤3)
    6. overwork_flag        — 1 if studying >7 hrs/day with <5 hrs sleep
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all derived features to the cleaned DataFrame.

    Parameters:
        df: Cleaned DataFrame (output of data_cleaning.clean_data)

    Returns:
        df: DataFrame with additional engineered feature columns
    """
    df = df.copy()

    # ── Feature 1: Sleep Deficit ───────────────────────────────
    # A student needs ~7 hours. deficit = max(0, 7 - actual_sleep)
    # A student sleeping 4 hrs → deficit = 3 (high risk signal)
    df["sleep_deficit"] = (7.0 - df["sleep_hours"]).clip(lower=0)

    # ── Feature 2: Study-Sleep Ratio ──────────────────────────
    # High ratio (e.g. 8 study / 4 sleep = 2.0) → burnout pattern
    # Healthy ratio is roughly ≤ 1.0
    df["study_sleep_ratio"] = df["daily_study_hours"] / df["sleep_hours"]

    # ── Feature 3: Stress Index ───────────────────────────────
    # Sum of family and financial stress scores
    # Range: 2–16. High values strongly correlate with burnout
    df["stress_index"] = df["family_stress_score"] + df["financial_stress_score"]

    # ── Feature 4: Academic Health Score ─────────────────────
    # Normalised composite: high GPA + high attendance + high completion = healthy
    # Range: 0–1 (best possible = 9.4/10 × 100/100 × 99/100 ≈ 0.93)
    df["academic_health"] = (
        (df["cgpa"] / 10.0) *
        (df["attendance_percent"] / 100.0) *
        (df["assignment_completion_rate"] / 100.0)
    )

    # ── Feature 5: Isolation Flag ─────────────────────────────
    # Binary flag: 1 if social_interaction_score ≤ 3 (very isolated)
    df["isolation_flag"] = (df["social_interaction_score"] <= 3).astype(int)

    # ── Feature 6: Overwork Flag ──────────────────────────────
    # Binary flag: 1 if studying >7 hrs AND sleeping <5 hrs
    # This combination is the strongest single burnout indicator
    df["overwork_flag"] = (
        (df["daily_study_hours"] > 7.0) & (df["sleep_hours"] < 5.0)
    ).astype(int)

    new_features = ["sleep_deficit", "study_sleep_ratio", "stress_index",
                    "academic_health", "isolation_flag", "overwork_flag"]
    print("✅ Feature Engineering complete. New features added:")
    for f in new_features:
        print(f"   + {f}")

    return df


def scale_features(X_train, X_test):
    """
    Apply StandardScaler to numeric features.
    Fit ONLY on training data; transform both train and test.

    Why: Random Forest doesn't strictly need scaling,
    but it ensures feature importance scores are comparable
    across features with very different ranges.

    Parameters:
        X_train: Training feature matrix
        X_test:  Testing feature matrix

    Returns:
        X_train_scaled, X_test_scaled, fitted scaler
    """
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
    print("✅ Feature scaling applied (StandardScaler — fit on train only)")
    return X_train_scaled, X_test_scaled, scaler


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.data_loader import load_data
    from src.data_cleaning import clean_data, get_X_y

    df   = clean_data(load_data())
    df   = engineer_features(df)
    X, y = get_X_y(df)
    print(f"\nTotal features after engineering: {X.shape[1]}")
    print(f"Feature list:\n{list(X.columns)}")
