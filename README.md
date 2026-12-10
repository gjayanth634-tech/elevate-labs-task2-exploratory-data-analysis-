# Task 1: Titanic Data Cleaning & Preprocessing

## Objective

Prepare the raw Titanic passenger dataset (`titanic.csv`) for downstream machine learning tasks by running a reproducible, modular data cleaning and preprocessing pipeline (`preprocess.py`).

## Dataset

- **Input file:** `titanic.csv` (standard Kaggle Titanic dataset containing passenger demographics, ticket/fare details, embarkation port, and survival labels).
- **Outputs:**
  - `outliers_boxplot.png` — Boxplots visualizing distributions and outliers for `Age` and `Fare` prior to capping.
  - `cleaned_titanic.csv` — Cleaned, encoded, and standardized dataset ready for modeling.

## Preprocessing Steps

`preprocess.py` executes five modular stages with progress logs at each step:

1. **Import & Explore (`load_and_explore`)**
   - Loads `titanic.csv` and logs dataset shape, column data types, per-column missing value counts, and numeric/categorical summary statistics.

2. **Handle Missing Values (`handle_missing_values`)**
   - Drops columns with >50% missing values (e.g., `Cabin`) and non-predictive identifier/high-cardinality text columns (`PassengerId`, `Name`, `Ticket`).
   - Imputes missing numeric values (e.g., `Age`, `Fare`) with the column **median**.
   - Imputes missing categorical values (e.g., `Embarked`) with the column **mode**.
   - Logs missing value counts before and after imputation.

3. **Outlier Visualization & Handling (`visualize_and_handle_outliers`)**
   - Generates and saves `outliers_boxplot.png` using `matplotlib` and `seaborn` for continuous numeric features (`Age`, `Fare`).
   - Caps extreme outliers using the **1.5 × IQR** rule (`[Q1 - 1.5 * IQR, Q3 + 1.5 * IQR]`) and logs bounds, values capped per column, and total unique rows affected.

4. **Categorical Encoding (`encode_categorical_features`)**
   - Applies `OneHotEncoder` (`scikit-learn`) to nominal features (`Sex`, `Embarked`, and any remaining categorical columns) with explicit feature names (`Sex_female`, `Sex_male`, `Embarked_C`, `Embarked_Q`, `Embarked_S`).
   - Preserves ordinal integer encoding for `Pclass` (`1`, `2`, `3`) and uses `OrdinalEncoder` if non-numeric.

5. **Feature Scaling (`scale_continuous_features`)**
   - Standardizes continuous numerical features (`Age`, `Fare`) using `StandardScaler` (`scikit-learn`) so each has mean ≈ 0 and standard deviation ≈ 1, while keeping target (`Survived`), count, and encoded columns unchanged.
   - Exports the processed dataframe to `cleaned_titanic.csv`.

## How to Run

### 1. Install Dependencies

Ensure Python 3.9+ is installed along with the required open-source libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### 2. Place Dataset & Execute

Place `titanic.csv` in the project root directory and run:

```bash
python preprocess.py
```

Optional CLI flags are also supported:

```bash
python preprocess.py --input path/to/titanic.csv --output cleaned_titanic.csv --plot outliers_boxplot.png
```
