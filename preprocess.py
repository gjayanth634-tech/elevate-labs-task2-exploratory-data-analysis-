"""Titanic Dataset Cleaning & Preprocessing Pipeline.

This script performs modular data cleaning and preprocessing on the Titanic
dataset (`titanic.csv`):
    1. Import & explore dataset shape, dtypes, missing counts, and summary stats.
    2. Handle missing values (median for numeric, mode for categorical; drop
       high-missingness/identifier columns unsuitable for modeling).
    3. Visualize numeric distributions with boxplots (`outliers_boxplot.png`)
       and cap extreme outliers using the 1.5 * IQR rule.
    4. Encode categorical features using One-Hot Encoding (and Ordinal/Label
       encoding where applicable) with clear feature names.
    5. Standardize continuous numerical features (`StandardScaler`) and export
       the cleaned dataset to `cleaned_titanic.csv`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

try:
    import seaborn as sns
except ImportError:
    sns = None


DEFAULT_INPUT_PATH = Path("titanic.csv")
DEFAULT_OUTPUT_PATH = Path("cleaned_titanic.csv")
DEFAULT_PLOT_PATH = Path("outliers_boxplot.png")

TARGET_COL = "Survived"
HIGH_MISSING_THRESHOLD = 0.50
IDENTIFIER_COLS = ("PassengerId", "Name", "Ticket")
CONTINUOUS_COLS = ("Age", "Fare")
NOMINAL_COLS = ("Sex", "Embarked")
CATEGORICAL_DTYPES = ("object", "category", "string")


def log_section(title: str) -> None:
    """Print a formatted section header for readable pipeline logs."""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def load_and_explore(input_path: Path) -> pd.DataFrame:
    """Load the Titanic CSV file and print exploratory diagnostics."""
    log_section("Step 1: Import & Explore")
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input dataset not found at '{input_path.resolve()}'. "
            "Place 'titanic.csv' in the working directory or pass --input."
        )

    df = pd.read_csv(input_path)
    print(f"Loaded '{input_path}' -> shape: {df.shape[0]} rows x {df.shape[1]} columns")

    print("\nColumn data types:")
    print(df.dtypes.to_string())

    print("\nMissing value counts per column:")
    missing = df.isna().sum()
    print(missing.to_string())

    print("\nSummary statistics (numeric columns):")
    print(df.describe().round(3).to_string())

    categorical_cols = df.select_dtypes(include=list(CATEGORICAL_DTYPES)).columns
    if len(categorical_cols) > 0:
        print("\nSummary statistics (categorical columns):")
        print(df[categorical_cols].describe().to_string())

    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Drop sparse/identifier columns and impute numeric (median) and categorical (mode) NaNs."""
    log_section("Step 2: Handle Missing Values")
    cleaned = df.copy()

    print("Missing values BEFORE handling:")
    print(cleaned.isna().sum().to_string())

    # Drop columns whose missingness exceeds the threshold (e.g., Cabin ~77% missing).
    missing_ratio = cleaned.isna().mean()
    sparse_cols = [
        col for col in missing_ratio.index
        if missing_ratio[col] > HIGH_MISSING_THRESHOLD and col != TARGET_COL
    ]
    if sparse_cols:
        print(
            f"\nDropping high-missingness columns (>{HIGH_MISSING_THRESHOLD:.0%} missing): "
            f"{sparse_cols}"
        )
        cleaned = cleaned.drop(columns=sparse_cols)

    # Drop non-predictive identifier columns if present so categorical encoding stays clean.
    id_cols_present = [col for col in IDENTIFIER_COLS if col in cleaned.columns]
    if id_cols_present:
        print(f"Dropping identifier/high-cardinality text columns: {id_cols_present}")
        cleaned = cleaned.drop(columns=id_cols_present)

    # Impute numeric columns with their median.
    numeric_cols = cleaned.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        n_missing = int(cleaned[col].isna().sum())
        if n_missing > 0:
            median_val = float(cleaned[col].median())
            cleaned[col] = cleaned[col].fillna(median_val)
            print(f"Imputed {n_missing} missing value(s) in '{col}' with median={median_val:.4f}")

    # Impute categorical columns with their mode.
    categorical_cols = cleaned.select_dtypes(include=list(CATEGORICAL_DTYPES)).columns.tolist()
    for col in categorical_cols:
        n_missing = int(cleaned[col].isna().sum())
        if n_missing > 0:
            mode_series = cleaned[col].mode(dropna=True)
            if mode_series.empty:
                continue
            mode_val = mode_series.iloc[0]
            cleaned[col] = cleaned[col].fillna(mode_val)
            print(f"Imputed {n_missing} missing value(s) in '{col}' with mode='{mode_val}'")

    print("\nMissing values AFTER handling:")
    print(cleaned.isna().sum().to_string())
    return cleaned


def visualize_and_handle_outliers(
    df: pd.DataFrame,
    plot_path: Path,
    columns: tuple[str, ...] = CONTINUOUS_COLS,
) -> pd.DataFrame:
    """Save boxplots for key numeric columns and cap extreme outliers via 1.5 * IQR."""
    log_section("Step 3: Outlier Visualization & Handling")
    processed = df.copy()
    target_cols = [col for col in columns if col in processed.columns]

    if not target_cols:
        print("No target continuous columns found for outlier handling; skipping.")
        return processed

    # Plot distributions and outliers before capping.
    if sns is not None:
        sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, len(target_cols), figsize=(6 * len(target_cols), 5))
    if len(target_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, target_cols):
        if sns is not None:
            sns.boxplot(y=processed[col], ax=ax, color="#4C72B0", width=0.45)
        else:
            ax.boxplot(
                processed[col].dropna(),
                patch_artist=True,
                widths=0.45,
                boxprops={"facecolor": "#4C72B0"},
            )
            ax.grid(axis="y", linestyle="--", alpha=0.6)
        ax.set_title(f"{col} Distribution (Before IQR Capping)", fontsize=12, fontweight="bold")
        ax.set_ylabel(col, fontsize=11)

    fig.suptitle("Titanic Numeric Feature Outliers", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved outlier boxplot to '{plot_path}'")

    # Cap outliers using the 1.5 * IQR rule.
    rows_affected_mask = pd.Series(False, index=processed.index)
    for col in target_cols:
        q1 = float(processed[col].quantile(0.25))
        q3 = float(processed[col].quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_mask = (processed[col] < lower_bound) | (processed[col] > upper_bound)
        n_outliers = int(outlier_mask.sum())
        rows_affected_mask = rows_affected_mask | outlier_mask

        processed[col] = processed[col].clip(lower=lower_bound, upper=upper_bound)
        print(
            f"Column '{col}': IQR bounds=[{lower_bound:.2f}, {upper_bound:.2f}] -> "
            f"capped {n_outliers} outlier value(s)"
        )

    print(f"Total unique rows affected by outlier capping: {int(rows_affected_mask.sum())}")
    return processed


def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode nominal categorical columns with One-Hot Encoding and ordinal columns cleanly."""
    log_section("Step 4: Categorical Encoding")
    encoded = df.copy()

    # One-Hot Encode nominal categorical features (plus any remaining object/category columns).
    remaining_cat_cols = encoded.select_dtypes(include=list(CATEGORICAL_DTYPES)).columns.tolist()
    ohe_cols = [col for col in NOMINAL_COLS if col in encoded.columns]
    for col in remaining_cat_cols:
        if col not in ohe_cols and col != TARGET_COL:
            ohe_cols.append(col)

    if ohe_cols:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        transformed = encoder.fit_transform(encoded[ohe_cols])
        feature_names = encoder.get_feature_names_out(ohe_cols).tolist()
        ohe_df = pd.DataFrame(transformed, columns=feature_names, index=encoded.index)

        encoded = pd.concat([encoded.drop(columns=ohe_cols), ohe_df], axis=1)
        print(f"One-Hot Encoded columns {ohe_cols} -> {feature_names}")
    else:
        print("No nominal categorical columns found for One-Hot Encoding.")

    # Ensure ordinal 'Pclass' (if stored as non-numeric) is ordinally encoded.
    if "Pclass" in encoded.columns and not pd.api.types.is_numeric_dtype(encoded["Pclass"]):
        ord_encoder = OrdinalEncoder(categories=[[1, 2, 3]])
        encoded["Pclass"] = ord_encoder.fit_transform(encoded[["Pclass"]]).astype(int)
        print("Applied OrdinalEncoder to 'Pclass'.")
    elif "Pclass" in encoded.columns:
        print("'Pclass' is already numeric ordinal (1, 2, 3); preserved as-is.")

    print(f"Dataset shape after encoding: {encoded.shape[0]} rows x {encoded.shape[1]} columns")
    return encoded


def scale_continuous_features(
    df: pd.DataFrame,
    columns: tuple[str, ...] = CONTINUOUS_COLS,
) -> pd.DataFrame:
    """Standardize continuous numerical features using StandardScaler."""
    log_section("Step 5: Feature Scaling")
    scaled = df.copy()
    cols_to_scale = [col for col in columns if col in scaled.columns]

    if not cols_to_scale:
        print("No continuous columns found to scale; skipping.")
        return scaled

    scaler = StandardScaler()
    scaled[cols_to_scale] = scaler.fit_transform(scaled[cols_to_scale])

    print(f"Applied StandardScaler to continuous columns: {cols_to_scale}")
    for col in cols_to_scale:
        print(
            f"  - '{col}': mean={scaled[col].mean():.4f}, "
            f"std={scaled[col].std(ddof=0):.4f}, "
            f"min={scaled[col].min():.4f}, max={scaled[col].max():.4f}"
        )

    return scaled


def run_pipeline(input_path: Path, output_path: Path, plot_path: Path) -> pd.DataFrame:
    """Execute the full Titanic data cleaning and preprocessing pipeline."""
    df = load_and_explore(input_path)
    df = handle_missing_values(df)
    df = visualize_and_handle_outliers(df, plot_path=plot_path)
    df = encode_categorical_features(df)
    df = scale_continuous_features(df)

    df.to_csv(output_path, index=False)
    log_section("Pipeline Complete")
    print(f"Saved cleaned dataset to '{output_path}' ({df.shape[0]} rows x {df.shape[1]} columns)")
    print(f"Final columns: {list(df.columns)}")
    return df


def parse_args() -> argparse.Namespace:
    """Parse optional command-line arguments for file paths."""
    parser = argparse.ArgumentParser(
        description="Clean and preprocess the Titanic dataset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to the raw Titanic CSV file (default: titanic.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to write the cleaned CSV file (default: cleaned_titanic.csv)",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=DEFAULT_PLOT_PATH,
        help="Path to save the outlier boxplot image (default: outliers_boxplot.png)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(input_path=args.input, output_path=args.output, plot_path=args.plot)
