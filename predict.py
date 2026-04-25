"""
src/predict.py
───────────────
Predict the mental wellness label for a new student
using the saved Random Forest model.

Usage:
    python src/predict.py

The script prompts for student details interactively
and returns one of: Healthy / Moderate / At Risk / Burnout
"""

import sys
import os
import numpy as np
import pandas as pd
import joblib

# Auto-detect project root regardless of where PyCharm runs from
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)


LABEL_NAMES = {0: "Healthy", 1: "Moderate", 2: "At Risk", 3: "Burnout"}
LABEL_EMOJI = {0: "✅", 1: "🟡", 2: "🟠", 3: "🔴"}
LABEL_ACTION = {
    0: "Great! Keep maintaining healthy habits — sleep well and stay active.",
    1: "Some stress detected. Consider reducing screen time and exercising more.",
    2: "Early warning signs present. Please talk to a counselor or mentor soon.",
    3: "Critical burnout detected. Seek immediate counseling support. You matter! 💙",
}

DEPT_MAP = {"CSE": 0, "ECE": 1, "EEE": 2, "IT": 3, "MECH": 4}


def get_input(prompt: str, dtype=float, choices=None):
    """Helper to prompt user for validated input."""
    while True:
        try:
            val = input(f"  {prompt}: ").strip()
            if choices:
                val_upper = val.upper()
                if val_upper not in choices:
                    print(f"  ⚠️  Please enter one of: {choices}")
                    continue
                return val_upper
            return dtype(val)
        except ValueError:
            print(f"  ⚠️  Invalid input. Expected {dtype.__name__}.")


def collect_student_data() -> pd.DataFrame:
    """
    Interactively collect student details from the user.
    Returns a single-row DataFrame with all features.
    """
    print("\n" + "=" * 55)
    print("  🎓 STUDENT BURNOUT PREDICTOR — New Prediction")
    print("=" * 55)
    print("  Enter student details below:\n")

    age         = get_input("Age (e.g. 20)", int)
    gender      = get_input("Gender [M/F]", str, choices=["M", "F"])
    year        = get_input("Academic Year [1-4]", int)
    dept        = get_input("Department [CSE/ECE/EEE/IT/MECH]", str,
                            choices=list(DEPT_MAP.keys()))
    study_hrs   = get_input("Daily study hours (e.g. 6.5)", float)
    sleep_hrs   = get_input("Daily sleep hours (e.g. 6.0)", float)
    screen_hrs  = get_input("Daily screen time hours (e.g. 3.5)", float)
    activity    = get_input("Physical activity days/week [0-7]", int)
    social      = get_input("Social interaction score [1-10]", int)
    completion  = get_input("Assignment completion rate % (e.g. 85)", float)
    attendance  = get_input("Attendance % (e.g. 90)", float)
    cgpa        = get_input("CGPA (e.g. 7.5)", float)
    job         = get_input("Part-time job? [Yes/No]", str, choices=["YES", "NO"])
    fam_stress  = get_input("Family stress score [1-10]", int)
    fin_stress  = get_input("Financial stress score [1-10]", int)
    backlogs    = get_input("Number of backlogs (e.g. 0)", int)
    counseling  = get_input("Counseling sessions this semester (e.g. 0)", int)
    burnout_sc  = get_input("Self-rated burnout score [0-100]", int)

    # Encode categoricals
    gender_enc  = 1 if gender == "M" else 0
    job_enc     = 1 if job == "YES" else 0
    dept_enc    = DEPT_MAP.get(dept, 0)

    # Build feature dict
    row = {
        "age": age, "gender": gender_enc, "year": year,
        "department": dept_enc,
        "daily_study_hours": study_hrs, "sleep_hours": sleep_hrs,
        "screen_time_hours": screen_hrs,
        "physical_activity_days": activity,
        "social_interaction_score": social,
        "assignment_completion_rate": completion,
        "attendance_percent": attendance,
        "cgpa": cgpa, "part_time_job": job_enc,
        "family_stress_score": fam_stress,
        "financial_stress_score": fin_stress,
        "num_backlogs": backlogs,
        "counseling_sessions": counseling,
        "burnout_score": burnout_sc,
    }

    # Engineered features (must match feature_engineering.py)
    row["sleep_deficit"]     = max(0.0, 7.0 - sleep_hrs)
    row["study_sleep_ratio"] = study_hrs / sleep_hrs if sleep_hrs > 0 else 0
    row["stress_index"]      = fam_stress + fin_stress
    row["academic_health"]   = (cgpa / 10.0) * (attendance / 100.0) * (completion / 100.0)
    row["isolation_flag"]    = 1 if social <= 3 else 0
    row["overwork_flag"]     = 1 if (study_hrs > 7.0 and sleep_hrs < 5.0) else 0

    return pd.DataFrame([row])


def predict(df_input: pd.DataFrame) -> None:
    """Load saved model and predict wellness label."""
    model_path  = "outputs/models/rf_model.pkl"
    scaler_path = "outputs/models/scaler.pkl"

    if not os.path.exists(model_path):
        print("⚠️  Model not found. Please run main.py first to train the model.")
        return

    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    # Align column order to training set
    feature_cols = model.feature_names_in_
    df_input = df_input.reindex(columns=feature_cols, fill_value=0)

    # Scale
    import numpy as np
    X_scaled = pd.DataFrame(
        scaler.transform(df_input),
        columns=df_input.columns
    )
    # Predict
    pred_code   = model.predict(X_scaled)[0]
    pred_proba  = model.predict_proba(X_scaled)[0]
    label       = LABEL_NAMES[pred_code]
    emoji       = LABEL_EMOJI[pred_code]
    action      = LABEL_ACTION[pred_code]

    print("\n" + "=" * 55)
    print("  PREDICTION RESULT")
    print("=" * 55)
    print(f"  Wellness Label : {emoji}  {label}")
    print(f"\n  Confidence by class:")
    for code, prob in enumerate(pred_proba):
        bar = "█" * int(prob * 30)
        print(f"   {LABEL_EMOJI[code]} {LABEL_NAMES[code]:<12} {bar:<30} {prob*100:.1f}%")
    print(f"\n  💬 Recommendation:\n  {action}")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    student_df = collect_student_data()
    predict(student_df)
