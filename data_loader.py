"""
src/data_loader.py
──────────────────
Loads the raw CSV dataset and performs basic validation checks.
"""

import pandas as pd
import os


def load_data(filepath: str = "data/student_burnout.csv") -> pd.DataFrame:
    """
    Load the student burnout CSV file into a DataFrame.

    Parameters:
        filepath (str): Path to the CSV file.

    Returns:
        pd.DataFrame: Raw DataFrame with all 21 columns.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at: {filepath}")

    df = pd.read_csv(filepath)
    print(f"✅ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def validate_data(df: pd.DataFrame) -> None:
    """
    Run basic validation checks on the raw DataFrame.
    Prints a summary report of data quality.

    Checks:
        - Missing values per column
        - Duplicate rows
        - Data types
        - Value ranges for key columns
    """
    print("\n" + "=" * 50)
    print("  DATA VALIDATION REPORT")
    print("=" * 50)

    # Missing values
    nulls = df.isnull().sum()
    null_cols = nulls[nulls > 0]
    if null_cols.empty:
        print("✅ No missing values found in any column.")
    else:
        print(f"⚠️  Missing values detected:\n{null_cols}")

    # Duplicates
    dups = df.duplicated().sum()
    print(f"{'✅' if dups == 0 else '⚠️ '} Duplicate rows: {dups}")

    # Column dtypes
    print(f"\n📋 Column Data Types:\n{df.dtypes.to_string()}")

    # Key range checks
    print("\n📊 Key Column Ranges:")
    for col in ["burnout_score", "sleep_hours", "cgpa", "daily_study_hours"]:
        if col in df.columns:
            print(f"   {col:30s} min={df[col].min():.2f}  max={df[col].max():.2f}")

    # Label distribution
    if "mental_wellness_label" in df.columns:
        print(f"\n🏷️  Label Distribution:\n{df['mental_wellness_label'].value_counts().to_string()}")

    print("=" * 50 + "\n")


if __name__ == "__main__":
    df = load_data()
    validate_data(df)
