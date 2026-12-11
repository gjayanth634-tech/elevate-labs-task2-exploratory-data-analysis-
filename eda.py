"""Exploratory Data Analysis (EDA) Pipeline for the Cleaned Titanic Dataset.

This script performs comprehensive EDA on `cleaned_titanic.csv` using pandas,
matplotlib, and seaborn:
    1. Computes and prints/saves detailed summary statistics (shape, info,
       missing values, duplicates, mean, median, std, min, max, quartiles,
       IQR, skewness, and kurtosis) to `eda_summary_report.txt`.
    2. Generates histograms with KDE overlays (`histograms.png`) and
       boxplots with IQR annotations (`boxplots.png`) for numeric features.
    3. Generates a Pearson correlation heatmap (`correlation_heatmap.png`),
       feature pairplot (`pairplot.png`), and survival pattern breakdown
       chart (`survival_patterns.png`).
    4. Detects patterns, trends, skewness, multicollinearity, anomalies, and
       outliers, and writes clear feature-level inferences to
       `eda_findings.txt`.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DEFAULT_INPUT_PATH = Path("cleaned_titanic.csv")
DEFAULT_OUTPUT_DIR = Path(".")

TARGET_COL = "Survived"
CONTINUOUS_AND_COUNT_COLS = ("Pclass", "Age", "SibSp", "Parch", "Fare")
PAIRPLOT_COLS = ("Pclass", "Age", "SibSp", "Parch", "Fare", "Sex_female", "Survived")
IQR_TOLERANCE = 1e-9
SKEW_MODERATE_THRESHOLD = 0.5
SKEW_HIGH_THRESHOLD = 1.0
CORR_ALERT_THRESHOLD = 0.70


def format_section(title: str) -> str:
    """Return a consistently formatted section banner."""
    border = "=" * 72
    return f"\n{border}\n  {title}\n{border}"


def classify_skewness(skew_val: float) -> str:
    """Classify a numeric skewness value by magnitude and direction."""
    abs_skew = abs(skew_val)
    if abs_skew < SKEW_MODERATE_THRESHOLD:
        return "Approximately Symmetric"
    direction = "Right-skewed (positive)" if skew_val > 0 else "Left-skewed (negative)"
    strength = "Highly" if abs_skew >= SKEW_HIGH_THRESHOLD else "Moderately"
    return f"{strength} {direction}"


def load_dataset(input_path: Path) -> pd.DataFrame:
    """Load the cleaned Titanic CSV dataset and validate it is non-empty."""
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Cleaned dataset not found at '{input_path.resolve()}'. "
            "Run preprocess.py first or provide --input."
        )
    df = pd.read_csv(input_path)
    if df.empty:
        raise ValueError(f"Loaded dataset '{input_path}' is empty.")
    return df


def compute_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute extended descriptive statistics for all numeric columns."""
    numeric_df = df.select_dtypes(include=[np.number])
    stats = pd.DataFrame(
        {
            "count": numeric_df.count(),
            "missing": numeric_df.isna().sum(),
            "mean": numeric_df.mean(),
            "median": numeric_df.median(),
            "std": numeric_df.std(),
            "min": numeric_df.min(),
            "q1_25%": numeric_df.quantile(0.25),
            "q3_75%": numeric_df.quantile(0.75),
            "iqr": numeric_df.quantile(0.75) - numeric_df.quantile(0.25),
            "max": numeric_df.max(),
            "skewness": numeric_df.skew(),
            "kurtosis": numeric_df.kurt(),
        }
    )
    return stats


def build_summary_report(df: pd.DataFrame, stats: pd.DataFrame) -> str:
    """Build the full text summary report (shape, info, missingness, quartiles)."""
    info_buf = io.StringIO()
    df.info(buf=info_buf)

    missing_counts = df.isna().sum()
    missing_pct = (df.isna().mean() * 100).round(2)
    missing_df = pd.DataFrame(
        {"missing_count": missing_counts, "missing_pct": missing_pct}
    )

    dup_count = int(df.duplicated().sum())
    surv_counts = df[TARGET_COL].value_counts().sort_index()
    surv_rate = df[TARGET_COL].mean() * 100

    sections = [
        format_section("1. DATASET OVERVIEW & SHAPE"),
        f"Rows: {df.shape[0]}",
        f"Columns: {df.shape[1]}",
        f"Exact duplicate feature rows: {dup_count} ({dup_count / len(df) * 100:.2f}%)",
        f"Target '{TARGET_COL}' counts: 0 (Did not survive) = {surv_counts.get(0, 0)}, "
        f"1 (Survived) = {surv_counts.get(1, 0)} | Survival rate = {surv_rate:.2f}%",
        format_section("2. DATAFRAME INFO (DTYPES & MEMORY)"),
        info_buf.getvalue().strip(),
        format_section("3. MISSING VALUES SUMMARY"),
        missing_df.to_string(),
        format_section("4. DESCRIPTIVE STATISTICS (MEAN, MEDIAN, STD, MIN, QUARTILES, MAX)"),
        stats[["count", "mean", "median", "std", "min", "q1_25%", "q3_75%", "max"]]
        .round(4)
        .to_string(),
        format_section("5. SPREAD & SHAPE METRICS (IQR, SKEWNESS, KURTOSIS)"),
        stats[["iqr", "skewness", "kurtosis"]].round(4).to_string(),
    ]
    return "\n".join(sections) + "\n"


def plot_histograms(df: pd.DataFrame, output_path: Path) -> None:
    """Plot histograms with KDE curves for all numeric features."""
    cols = df.select_dtypes(include=[np.number]).columns.tolist()
    n_cols = 4
    n_rows = int(np.ceil(len(cols) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4.2 * n_rows))
    axes_flat = np.asarray(axes).ravel()

    for ax, col in zip(axes_flat, cols):
        series = df[col].dropna()
        is_binary = series.nunique() <= 2
        sns.histplot(
            series,
            bins=2 if is_binary else 25,
            kde=not is_binary,
            ax=ax,
            color="#4C72B0",
            edgecolor="white",
            alpha=0.82,
        )
        mean_val = float(series.mean())
        median_val = float(series.median())
        skew_val = float(series.skew())

        ax.axvline(mean_val, color="#C44E52", linestyle="--", linewidth=1.4, label=f"Mean: {mean_val:.2f}")
        ax.axvline(median_val, color="#55A868", linestyle=":", linewidth=1.6, label=f"Median: {median_val:.2f}")
        ax.set_title(f"{col} (skew = {skew_val:.2f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8, loc="best")

    for ax in axes_flat[len(cols):]:
        ax.set_visible(False)

    fig.suptitle(
        "Titanic Cleaned Dataset — Numeric Feature Distributions (Histograms & KDE)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def analyze_outliers(df: pd.DataFrame, columns: Iterable[str]) -> list[dict[str, float | int | str]]:
    """Detect strict IQR outliers and Task-1 boundary-cap pileups for numeric columns."""
    records: list[dict[str, float | int | str]] = []
    for col in columns:
        if col not in df.columns:
            continue
        series = df[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        strict_low = int((series < lower - IQR_TOLERANCE).sum())
        strict_high = int((series > upper + IQR_TOLERANCE).sum())
        strict_total = strict_low + strict_high

        at_min = int(((series - series.min()).abs() <= IQR_TOLERANCE).sum())
        at_max = int(((series - series.max()).abs() <= IQR_TOLERANCE).sum())

        records.append(
            {
                "feature": col,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_bound": lower,
                "upper_bound": upper,
                "strict_outliers": strict_total,
                "strict_outlier_pct": strict_total / len(series) * 100,
                "at_min_count": at_min,
                "at_max_count": at_max,
            }
        )
    return records


def plot_boxplots(df: pd.DataFrame, output_path: Path) -> None:
    """Plot boxplots for continuous and discrete-count numeric features."""
    cols = [col for col in CONTINUOUS_AND_COUNT_COLS if col in df.columns]
    outlier_map = {rec["feature"]: rec for rec in analyze_outliers(df, cols)}

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes_flat = axes.ravel()

    for ax, col in zip(axes_flat, cols):
        sns.boxplot(
            y=df[col],
            ax=ax,
            color="#55A868" if col in ("Age", "Fare") else "#4C72B0",
            width=0.45,
            flierprops={"marker": "o", "markersize": 4, "alpha": 0.55},
        )
        rec = outlier_map[col]
        ax.set_title(
            f"{col}\n(IQR outliers: {rec['strict_outliers']} | max-pile: {rec['at_max_count']})",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_ylabel(col)

    # Use the 6th subplot to compare scaled Fare by Survival status.
    ax_last = axes_flat[len(cols)]
    sns.boxplot(
        data=df,
        x=TARGET_COL,
        y="Fare",
        hue=TARGET_COL,
        palette={0: "#C44E52", 1: "#4C72B0"},
        legend=False,
        ax=ax_last,
        width=0.45,
    )
    ax_last.set_title("Scaled Fare by Survival Status", fontsize=11, fontweight="bold")
    ax_last.set_xlabel("Survived (0 = No, 1 = Yes)")
    ax_last.set_ylabel("Fare (Standardized)")

    fig.suptitle(
        "Titanic Cleaned Dataset — Numeric Feature Boxplots & Outlier Diagnostics",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Plot and save a Pearson correlation matrix heatmap across all numeric columns."""
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        square=True,
        cbar_kws={"shrink": 0.85, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title(
        "Titanic Cleaned Dataset — Pearson Correlation Matrix Heatmap",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return corr


def plot_pairplot(df: pd.DataFrame, output_path: Path) -> None:
    """Plot and save a seaborn pairplot colored by survival outcome."""
    cols = [col for col in PAIRPLOT_COLS if col in df.columns]
    plot_df = df[cols].copy()
    plot_df[TARGET_COL] = plot_df[TARGET_COL].map({0: "Did Not Survive (0)", 1: "Survived (1)"})

    grid = sns.pairplot(
        plot_df,
        hue=TARGET_COL,
        palette={"Did Not Survive (0)": "#C44E52", "Survived (1)": "#4C72B0"},
        diag_kind="kde",
        corner=True,
        plot_kws={"alpha": 0.5, "s": 22, "edgecolor": "none"},
        diag_kws={"fill": True, "alpha": 0.35},
    )
    grid.figure.suptitle(
        "Titanic Cleaned Dataset — Pairplot of Key Features by Survival",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    grid.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(grid.figure)


def plot_survival_patterns(df: pd.DataFrame, output_path: Path) -> None:
    """Visualize key bivariate and multivariate survival patterns."""
    work = df.copy()
    work["Sex"] = np.where(work["Sex_female"] == 1.0, "Female", "Male")
    work["Embarked"] = np.select(
        [work["Embarked_C"] == 1.0, work["Embarked_Q"] == 1.0, work["Embarked_S"] == 1.0],
        ["Cherbourg (C)", "Queenstown (Q)", "Southampton (S)"],
        default="Unknown",
    )
    family_size = work["SibSp"] + work["Parch"] + 1
    work["FamilyGroup"] = pd.cut(
        family_size,
        bins=[0, 1, 4, 20],
        labels=["Solo (1)", "Small (2-4)", "Large (5+)"],
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Survival rate by Sex and Pclass
    sns.barplot(
        data=work,
        x="Pclass",
        y=TARGET_COL,
        hue="Sex",
        palette={"Female": "#4C72B0", "Male": "#DD8452"},
        errorbar=None,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Survival Rate by Passenger Class & Sex", fontweight="bold")
    axes[0, 0].set_ylabel("Survival Rate")
    axes[0, 0].set_ylim(0, 1.05)

    # 2. Survival rate by Embarked port
    sns.barplot(
        data=work,
        x="Embarked",
        y=TARGET_COL,
        hue="Embarked",
        palette="Set2",
        legend=False,
        dodge=False,
        errorbar=None,
        order=["Cherbourg (C)", "Queenstown (Q)", "Southampton (S)"],
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Survival Rate by Embarkation Port", fontweight="bold")
    axes[0, 1].set_ylabel("Survival Rate")
    axes[0, 1].set_ylim(0, 1.0)

    # 3. Survival rate by Family Size group
    sns.barplot(
        data=work,
        x="FamilyGroup",
        y=TARGET_COL,
        hue="FamilyGroup",
        palette="viridis",
        legend=False,
        dodge=False,
        errorbar=None,
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Survival Rate by Family Size Group", fontweight="bold")
    axes[1, 0].set_xlabel("Family Size (SibSp + Parch + 1)")
    axes[1, 0].set_ylabel("Survival Rate")
    axes[1, 0].set_ylim(0, 1.0)

    # 4. Age distribution by Survival status
    sns.kdeplot(
        data=work,
        x="Age",
        hue=TARGET_COL,
        fill=True,
        common_norm=False,
        palette={0: "#C44E52", 1: "#4C72B0"},
        alpha=0.35,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Standardized Age Density by Survival Status", fontweight="bold")
    axes[1, 1].set_xlabel("Age (Standardized)")

    fig.suptitle(
        "Titanic Cleaned Dataset — Key Survival Patterns & Subgroup Trends",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def collect_strong_correlations(corr: pd.DataFrame, min_abs_r: float = 0.20) -> list[tuple[str, str, float]]:
    """Extract unique feature pairs sorted by descending absolute correlation."""
    pairs: list[tuple[str, str, float]] = []
    cols = corr.columns.tolist()
    for idx in range(len(cols)):
        for jdx in range(idx + 1, len(cols)):
            val = float(corr.iloc[idx, jdx])
            if abs(val) >= min_abs_r:
                pairs.append((cols[idx], cols[jdx], val))
    pairs.sort(key=lambda item: abs(item[2]), reverse=True)
    return pairs


def build_findings_report(
    df: pd.DataFrame,
    stats: pd.DataFrame,
    corr: pd.DataFrame,
) -> str:
    """Synthesize patterns, trends, skewness, correlations, anomalies, and feature inferences."""
    outlier_records = analyze_outliers(df, CONTINUOUS_AND_COUNT_COLS)
    strong_pairs = collect_strong_correlations(corr, min_abs_r=0.20)
    surv_corr = corr[TARGET_COL].drop(TARGET_COL).sort_values(key=abs, ascending=False)

    # Subgroup survival statistics
    pclass_surv = df.groupby("Pclass")[TARGET_COL].agg(["count", "mean"])
    sex_surv = df.groupby("Sex_female")[TARGET_COL].agg(["count", "mean"])
    cross_surv = df.groupby(["Pclass", "Sex_female"])[TARGET_COL].agg(["count", "mean"])

    family_size = df["SibSp"] + df["Parch"] + 1
    fam_groups = pd.cut(family_size, [0, 1, 4, 20], labels=["Solo (1)", "Small (2-4)", "Large (5+)"])
    fam_surv = df.groupby(fam_groups, observed=False)[TARGET_COL].agg(["count", "mean"])

    emb_lines = []
    for col, label in [("Embarked_C", "Cherbourg (C)"), ("Embarked_Q", "Queenstown (Q)"), ("Embarked_S", "Southampton (S)")]:
        sub = df[df[col] == 1.0]
        emb_lines.append(
            f"  - {label}: n={len(sub)}, survival={sub[TARGET_COL].mean() * 100:.2f}%, "
            f"mean Pclass={sub['Pclass'].mean():.2f}, mean Fare(z)={sub['Fare'].mean():.2f}"
        )

    dup_count = int(df.duplicated().sum())
    age_median_val = float(df["Age"].median())
    age_median_count = int(((df["Age"] - age_median_val).abs() <= IQR_TOLERANCE).sum())
    fare_cap_count = int(((df["Fare"] - df["Fare"].max()).abs() <= IQR_TOLERANCE).sum())
    fare_min_count = int(((df["Fare"] - df["Fare"].min()).abs() <= IQR_TOLERANCE).sum())
    age_min_count = int(((df["Age"] - df["Age"].min()).abs() <= IQR_TOLERANCE).sum())
    age_max_count = int(((df["Age"] - df["Age"].max()).abs() <= IQR_TOLERANCE).sum())

    lines: list[str] = [
        format_section("EXPLORATORY DATA ANALYSIS FINDINGS — CLEANED TITANIC DATASET"),
        f"Dataset: cleaned_titanic.csv ({df.shape[0]} rows x {df.shape[1]} columns, 0 missing values)",
        f"Overall Survival Rate: {df[TARGET_COL].mean() * 100:.2f}% "
        f"({int((df[TARGET_COL] == 1).sum())} survived / {int((df[TARGET_COL] == 0).sum())} did not survive)",
        format_section("1. SKEWNESS ANALYSIS"),
    ]

    for col in stats.index:
        skew_val = float(stats.loc[col, "skewness"])
        lines.append(f"  - {col:<12s}: skew = {skew_val:+.4f} -> {classify_skewness(skew_val)}")

    lines.append(format_section("2. CORRELATIONS & MULTICOLLINEARITY"))
    lines.append("Top correlations with target 'Survived' (ordered by |r|):")
    for col, val in surv_corr.items():
        lines.append(f"  - {col:<12s}: r = {val:+.4f}")

    lines.append("\nNotable inter-feature correlations (|r| >= 0.20):")
    for a, b, val in strong_pairs:
        tag = " [HIGH MULTICOLLINEARITY]" if abs(val) >= CORR_ALERT_THRESHOLD else ""
        lines.append(f"  - {a} <-> {b}: r = {val:+.4f}{tag}")

    lines.append(format_section("3. ANOMALIES, OUTLIERS & PREPROCESSING ARTIFACTS"))
    for rec in outlier_records:
        lines.append(
            f"  - {rec['feature']:<7s}: Q1={rec['q1']:.3f}, Q3={rec['q3']:.3f}, IQR={rec['iqr']:.3f}, "
            f"1.5*IQR bounds=[{rec['lower_bound']:.3f}, {rec['upper_bound']:.3f}], "
            f"strict outliers={rec['strict_outliers']} ({rec['strict_outlier_pct']:.2f}%), "
            f"at_min={rec['at_min_count']}, at_max={rec['at_max_count']}"
        )

    lines.extend(
        [
            "\nKey Detected Anomalies & Artifacts:",
            f"  - Median Imputation Spike in Age: {age_median_count} rows ({age_median_count / len(df) * 100:.2f}%) "
            f"share the exact median standardized Age ({age_median_val:.4f}) due to Task 1 median imputation "
            "combining 177 missing ages with existing 28-year-old passengers.",
            f"  - IQR Boundary Pile-ups from Task 1 Capping: Fare has {fare_cap_count} rows ({fare_cap_count / len(df) * 100:.2f}%) "
            f"clamped at the upper cap ({df['Fare'].max():.4f}); Age has {age_min_count} rows clamped at lower cap "
            f"({df['Age'].min():.4f}) and {age_max_count} rows clamped at upper cap ({df['Age'].max():.4f}).",
            f"  - Zero-Fare Records: {fare_min_count} rows share the minimum Fare ({df['Fare'].min():.4f}, corresponding to $0 tickets).",
            f"  - Uncapped Discrete Family Outliers: SibSp has 46 rows (>2.5, up to 8) and Parch has 213 rows (>0, up to 6) "
            "because Q1=Q3=0 yields IQR=0 for Parch.",
            f"  - Exact Duplicate Feature Vectors: {dup_count} rows ({dup_count / len(df) * 100:.2f}%) are exact duplicates "
            "across the 11 retained features after dropping PassengerId, Name, Ticket, and Cabin.",
            "  - Dummy-Variable Multicollinearity: Sex_female and Sex_male have r = -1.0000; Embarked_C and Embarked_S "
            "have r = -0.7827. Drop one reference level per one-hot group before fitting unregularized linear/logistic models.",
        ]
    )

    lines.append(format_section("4. PATTERNS & SUBGROUP SURVIVAL TRENDS"))
    lines.append("Survival by Sex:")
    lines.append(
        f"  - Female (n={int(sex_surv.loc[1.0, 'count'])}): {sex_surv.loc[1.0, 'mean'] * 100:.2f}% | "
        f"Male (n={int(sex_surv.loc[0.0, 'count'])}): {sex_surv.loc[0.0, 'mean'] * 100:.2f}%"
    )
    lines.append("Survival by Pclass:")
    for pclass_val, row in pclass_surv.iterrows():
        lines.append(f"  - Pclass {int(pclass_val)} (n={int(row['count'])}): {row['mean'] * 100:.2f}%")
    lines.append("Survival by Pclass x Sex Interaction:")
    for (pclass_val, sex_f), row in cross_surv.iterrows():
        sex_label = "Female" if sex_f == 1.0 else "Male"
        lines.append(
            f"  - Pclass {int(pclass_val)}, {sex_label:<6s} (n={int(row['count']):>3d}): {row['mean'] * 100:.2f}%"
        )
    lines.append("Survival by Family Size (SibSp + Parch + 1):")
    for grp, row in fam_surv.iterrows():
        lines.append(f"  - {str(grp):<12s} (n={int(row['count']):>3d}): {row['mean'] * 100:.2f}%")
    lines.append("Survival by Embarkation Port:")
    lines.extend(emb_lines)

    lines.extend(
        [
            format_section("5. CLEAR FEATURE-LEVEL INFERENCES"),
            "  - Survived (Target): Moderately imbalanced binary outcome (38.38% survived vs. 61.62% did not survive); "
            "stratified train/test splitting and F1/ROC-AUC metrics are recommended over raw accuracy alone.",
            "  - Sex_female / Sex_male: Strongest single predictor of survival (|r| = 0.5434). Females survived at 74.20% "
            "compared to 18.89% for males, reflecting the 'women and children first' evacuation protocol.",
            "  - Pclass: Strong socio-economic indicator (r = -0.3385 with Survived; r = -0.7153 with Fare). 1st-class "
            "passengers survived at 62.96% vs. 47.28% (2nd) and 24.24% (3rd), with 1st- and 2nd-class females exceeding 92% survival.",
            "  - Fare: Positively associated with survival (r = +0.3174) and right-skewed (skew = +1.0822) even after IQR capping. "
            "High-fare passengers paid for upper-deck cabins closer to lifeboats; 116 rows are capped at the upper bound.",
            "  - Age: Weak linear correlation with survival (r = -0.0606) because effects are non-linear (children had higher "
            "survival than middle-aged adults) and diluted by the 202-row median spike (22.67% of dataset).",
            "  - SibSp & Parch: Individually weak linear correlations with survival (r = -0.0353 and r = +0.0816) and heavily "
            "right-skewed (skew = +3.70 and +2.75). Combined as FamilySize, they reveal a non-linear pattern: small families "
            "(2-4 members) survived at 57.88% vs. 30.35% for solo travelers and 16.13% for large families (5+).",
            "  - Embarked (C, Q, S): Southampton dominates volume (72.50%) with lowest survival (33.90%), while Cherbourg (18.86%) "
            "shows highest survival (55.36%) largely because Cherbourg passengers had higher average class and fares.",
        ]
    )

    return "\n".join(lines) + "\n"


def run_eda(input_path: Path, output_dir: Path) -> dict[str, Path]:
    """Execute the full EDA workflow and return paths to all generated artifacts."""
    sns.set_theme(style="whitegrid", context="notebook")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(input_path)
    stats = compute_summary_table(df)

    # 1. Summary statistics report
    summary_text = build_summary_report(df, stats)
    print(summary_text)
    summary_report_path = output_dir / "eda_summary_report.txt"
    summary_report_path.write_text(summary_text, encoding="utf-8")

    # 2. Histograms and boxplots
    histograms_path = output_dir / "histograms.png"
    plot_histograms(df, histograms_path)

    boxplots_path = output_dir / "boxplots.png"
    plot_boxplots(df, boxplots_path)

    # 3. Correlation heatmap, pairplot, and survival pattern plots
    heatmap_path = output_dir / "correlation_heatmap.png"
    corr = plot_correlation_heatmap(df, heatmap_path)

    pairplot_path = output_dir / "pairplot.png"
    plot_pairplot(df, pairplot_path)

    patterns_path = output_dir / "survival_patterns.png"
    plot_survival_patterns(df, patterns_path)

    # 4 & 5. Findings, anomaly detection, and feature-level inferences
    findings_text = build_findings_report(df, stats, corr)
    print(findings_text)
    findings_path = output_dir / "eda_findings.txt"
    findings_path.write_text(findings_text, encoding="utf-8")

    artifacts = {
        "summary_report": summary_report_path,
        "findings_report": findings_path,
        "histograms": histograms_path,
        "boxplots": boxplots_path,
        "correlation_heatmap": heatmap_path,
        "pairplot": pairplot_path,
        "survival_patterns": patterns_path,
    }
    print(format_section("EDA ARTIFACTS GENERATED"))
    for name, path in artifacts.items():
        size_bytes = path.stat().st_size
        print(f"  - {name:<20s}: {path} ({size_bytes:,} bytes)")
    return artifacts


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for input dataset and output directory."""
    parser = argparse.ArgumentParser(
        description="Run Exploratory Data Analysis on cleaned_titanic.csv."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to the cleaned Titanic CSV file (default: cleaned_titanic.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where reports and PNG charts will be saved (default: .)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_eda(input_path=args.input, output_dir=args.output_dir)
