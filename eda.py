"""
src/eda.py
───────────
Exploratory Data Analysis — generates 5 publication-quality plots
saved to outputs/plots/.

Plots generated:
    1. burnout_distribution.png  — Burnout score histogram by label
    2. correlation_heatmap.png   — Feature correlation matrix
    3. sleep_vs_burnout.png      — Scatter: sleep hours vs burnout score
    4. label_counts.png          — Bar chart of wellness label distribution
    5. feature_boxplots.png      — Box plots: top 4 features by label
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os

# Color palette for wellness labels
LABEL_COLORS = {
    0: "#059669",   # Healthy   → green
    1: "#0284C7",   # Moderate  → sky blue
    2: "#D97706",   # At Risk   → amber
    3: "#DC2626",   # Burnout   → red
}
LABEL_NAMES = {0: "Healthy", 1: "Moderate", 2: "At Risk", 3: "Burnout"}

plt.rcParams.update({
    "font.family":    "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":     120,
})


def _save(fig, name: str, out_dir: str = "outputs/plots"):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"   💾 Saved: {path}")


# ─────────────────────────────────────────────────────────────
# Plot 1 — Burnout Score Distribution by Wellness Label
# ─────────────────────────────────────────────────────────────
def plot_burnout_distribution(df: pd.DataFrame, out_dir: str = "outputs/plots"):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for label_code, color in LABEL_COLORS.items():
        subset = df[df["mental_wellness_label"] == label_code]["burnout_score"]
        ax.hist(subset, bins=10, alpha=0.72, color=color,
                label=LABEL_NAMES[label_code], edgecolor="white", linewidth=0.7)
    ax.set_title("Burnout Score Distribution by Wellness Label", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Burnout Score (0–100)", fontsize=11)
    ax.set_ylabel("Number of Students", fontsize=11)
    ax.legend(title="Wellness Label", fontsize=10)
    ax.set_facecolor("#F8FAFC")
    fig.patch.set_facecolor("white")
    _save(fig, "burnout_distribution.png", out_dir)


# ─────────────────────────────────────────────────────────────
# Plot 2 — Correlation Heatmap
# ─────────────────────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame, out_dir: str = "outputs/plots"):
    # Select only numeric columns
    num_df = df.select_dtypes(include=[np.number])
    corr   = num_df.corr()

    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool))   # show only lower triangle
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="RdYlGn", center=0, linewidths=0.5,
        annot_kws={"size": 8}, ax=ax,
        cbar_kws={"shrink": 0.8}
    )
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold", pad=14)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    _save(fig, "correlation_heatmap.png", out_dir)


# ─────────────────────────────────────────────────────────────
# Plot 3 — Sleep Hours vs Burnout Score (Scatter)
# ─────────────────────────────────────────────────────────────
def plot_sleep_vs_burnout(df: pd.DataFrame, out_dir: str = "outputs/plots"):
    fig, ax = plt.subplots(figsize=(8, 5))
    for label_code, color in LABEL_COLORS.items():
        subset = df[df["mental_wellness_label"] == label_code]
        ax.scatter(subset["sleep_hours"], subset["burnout_score"],
                   color=color, label=LABEL_NAMES[label_code],
                   s=80, alpha=0.85, edgecolors="white", linewidth=0.8)

    # Trend line
    z = np.polyfit(df["sleep_hours"], df["burnout_score"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df["sleep_hours"].min(), df["sleep_hours"].max(), 100)
    ax.plot(x_line, p(x_line), "k--", linewidth=1.5, alpha=0.5, label="Trend line")

    ax.set_title("Sleep Hours vs Burnout Score", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Daily Sleep Hours", fontsize=11)
    ax.set_ylabel("Burnout Score", fontsize=11)
    ax.legend(title="Wellness Label", fontsize=9)
    ax.set_facecolor("#F8FAFC")
    _save(fig, "sleep_vs_burnout.png", out_dir)


# ─────────────────────────────────────────────────────────────
# Plot 4 — Wellness Label Count Bar Chart
# ─────────────────────────────────────────────────────────────
def plot_label_distribution(df: pd.DataFrame, out_dir: str = "outputs/plots"):
    counts = df["mental_wellness_label"].value_counts().sort_index()
    labels = [LABEL_NAMES[i] for i in counts.index]
    colors = [LABEL_COLORS[i] for i in counts.index]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, counts.values, color=colors, edgecolor="white",
                  linewidth=1.2, width=0.55)

    # Value labels on bars
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(val), ha="center", va="bottom", fontweight="bold", fontsize=12)

    ax.set_title("Student Count per Wellness Label", fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Students", fontsize=11)
    ax.set_ylim(0, counts.max() + 3)
    ax.set_facecolor("#F8FAFC")
    _save(fig, "label_counts.png", out_dir)


# ─────────────────────────────────────────────────────────────
# Plot 5 — Box Plots: Key Features by Label
# ─────────────────────────────────────────────────────────────
def plot_feature_boxplots(df: pd.DataFrame, out_dir: str = "outputs/plots"):
    features = ["sleep_hours", "daily_study_hours", "cgpa", "stress_index"]
    titles   = ["Sleep Hours", "Daily Study Hours", "CGPA", "Stress Index"]

    palette  = {k: v for k, v in LABEL_COLORS.items()}
    df_plot  = df.copy()
    df_plot["label_name"] = df_plot["mental_wellness_label"].map(LABEL_NAMES)
    label_order = ["Healthy", "Moderate", "At Risk", "Burnout"]
    color_list  = [LABEL_COLORS[k] for k in LABEL_COLORS]

    fig, axes = plt.subplots(1, 4, figsize=(14, 5))
    fig.suptitle("Key Features by Wellness Label", fontsize=14, fontweight="bold", y=1.02)

    for ax, feat, title in zip(axes, features, titles):
        # Check if feature exists (stress_index is engineered)
        if feat not in df_plot.columns:
            ax.set_visible(False)
            continue
        data_by_label = [
            df_plot[df_plot["label_name"] == lbl][feat].dropna().values
            for lbl in label_order
        ]
        bp = ax.boxplot(data_by_label, patch_artist=True, widths=0.55,
                        medianprops=dict(color="white", linewidth=2))
        for patch, color in zip(bp["boxes"], color_list):
            patch.set_facecolor(color)
            patch.set_alpha(0.82)
        ax.set_xticklabels(label_order, rotation=30, ha="right", fontsize=8)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_facecolor("#F8FAFC")

    plt.tight_layout()
    _save(fig, "feature_boxplots.png", out_dir)


# ─────────────────────────────────────────────────────────────
# Run all plots
# ─────────────────────────────────────────────────────────────
def run_eda(df: pd.DataFrame, out_dir: str = "outputs/plots"):
    print("\n📊 Running EDA — Generating plots...")
    plot_burnout_distribution(df, out_dir)
    plot_correlation_heatmap(df, out_dir)
    plot_sleep_vs_burnout(df, out_dir)
    plot_label_distribution(df, out_dir)
    plot_feature_boxplots(df, out_dir)
    print(f"✅ All 5 EDA plots saved to {out_dir}/\n")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.data_loader import load_data
    from src.data_cleaning import clean_data
    from src.feature_engineering import engineer_features

    df = engineer_features(clean_data(load_data()))
    run_eda(df)
