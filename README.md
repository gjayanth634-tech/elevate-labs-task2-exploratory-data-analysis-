# Titanic Data Preprocessing & Exploratory Data Analysis (Tasks 1 & 2)

This repository contains a reproducible, two-stage data preparation and exploratory data analysis (EDA) workflow for the Titanic passenger dataset (`titanic.csv` -> `cleaned_titanic.csv`).

---

## Task 1: Data Cleaning & Preprocessing (`preprocess.py`)

Prepares the raw Titanic dataset (`titanic.csv`) for downstream machine learning via five modular stages:

1. **Import & Explore (`load_and_explore`)** — Logs shape, dtypes, missingness, and summary statistics.
2. **Handle Missing Values (`handle_missing_values`)** — Drops high-missingness columns (`>50%`, e.g., `Cabin`) and identifier/text columns (`PassengerId`, `Name`, `Ticket`); imputes numeric NaNs with the **median** (`Age`) and categorical NaNs with the **mode** (`Embarked`).
3. **Outlier Visualization & Handling (`visualize_and_handle_outliers`)** — Saves `outliers_boxplot.png` prior to capping and clips `Age` and `Fare` using the `1.5 × IQR` rule.
4. **Categorical Encoding (`encode_categorical_features`)** — One-Hot Encodes `Sex` and `Embarked` (`Sex_female`, `Sex_male`, `Embarked_C`, `Embarked_Q`, `Embarked_S`) and preserves ordinal `Pclass` (`1`, `2`, `3`).
5. **Feature Scaling (`scale_continuous_features`)** — Standardizes `Age` and `Fare` via `StandardScaler` (mean ≈ 0, std ≈ 1) and exports `cleaned_titanic.csv`.

---

## Task 2: Exploratory Data Analysis (`eda.py`)

Performs comprehensive EDA on `cleaned_titanic.csv` (`891 rows × 11 columns`, `0` missing values) using `pandas`, `matplotlib`, and `seaborn`.

### EDA Pipeline Steps

1. **Summary Statistics & Integrity Checks (`compute_summary_table`, `build_summary_report`)**
   - Prints and saves dataset shape, `df.info()` dtypes/memory footprint, missing value counts, exact duplicate row count, target class balance, and full descriptive statistics (`count`, `mean`, `median`, `std`, `min`, `Q1`, `Q3`, `IQR`, `max`, `skewness`, `kurtosis`) to `eda_summary_report.txt`.
2. **Univariate Distributions (`plot_histograms`, `plot_boxplots`)**
   - `histograms.png`: Grid of histograms with KDE curves, mean/median reference lines, and skewness labels for all 11 numeric columns.
   - `boxplots.png`: Boxplots with IQR outlier and boundary-cap annotations for `Pclass`, `Age`, `SibSp`, `Parch`, and `Fare`, plus a stratified boxplot of standardized `Fare` by `Survived`.
3. **Bivariate & Multivariate Relationships (`plot_correlation_heatmap`, `plot_pairplot`, `plot_survival_patterns`)**
   - `correlation_heatmap.png`: Full `11 × 11` Pearson correlation matrix heatmap (`coolwarm`, annotated to 2 decimal places).
   - `pairplot.png`: Lower-triangle seaborn pairplot (`hue="Survived"`, KDE diagonals) across `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`, and `Sex_female`.
   - `survival_patterns.png`: Subgroup survival breakdowns by `Pclass × Sex`, `Embarked`, `FamilySize`, and `Age` density.
4. **Pattern, Anomaly & Inference Synthesis (`analyze_outliers`, `build_findings_report`)**
   - Automatically detects skewness regimes, high multicollinearity (`|r| >= 0.70`), strict IQR outliers, Task-1 capping pile-ups, median-imputation spikes, duplicate feature vectors, and subgroup survival patterns, exporting all findings to `eda_findings.txt`.

### Key EDA Findings

- **Overall Survival Balance:** `342` survived (`38.38%`) vs. `549` did not survive (`61.62%`).
- **Strongest Predictors of Survival:**
  - `Sex` (`|r| = 0.5434`): Females survived at **74.20%** vs. **18.89%** for males.
  - `Pclass` (`r = -0.3385`): 1st class survived at **62.96%**, 2nd class at **47.28%**, and 3rd class at **24.24%**. Combined with sex, 1st-class females reached **96.81%** survival and 2nd-class females **92.11%**, while 3rd-class males fell to **13.54%**.
  - `Fare` (`r = +0.3174`): Strongly negatively correlated with `Pclass` (`r = -0.7153`); higher fares correspond to higher survival.
- **Non-Linear Family & Age Trends:**
  - `FamilySize` (`SibSp + Parch + 1`) follows an inverted-U survival pattern: **Small families (2–4)** survived at **57.88%**, compared to **30.35%** for **Solo travelers (1)** and **16.13%** for **Large families (5+)**.
  - `Age` has near-zero linear correlation (`r = -0.0606`) because young children had elevated survival while the central adult distribution is heavily concentrated.
- **Embarkation Confounding:** Passengers from Cherbourg (`Embarked_C`) had **55.36%** survival vs. **38.96%** (Queenstown) and **33.90%** (Southampton), driven primarily by Cherbourg passengers having higher average class (`mean Pclass = 1.89`) and higher fares (`mean z = +0.55`).
- **Skewness, Outliers & Data Artifacts:**
  - `SibSp` (`+3.70`), `Parch` (`+2.75`), and `Fare` (`+1.08`) remain strongly right-skewed (`Age` is nearly symmetric at `+0.16` after IQR capping).
  - **Median Imputation Spike:** `202` rows (`22.67%`) share the exact median `Age` (`-0.0861`) after Task 1 median imputation.
  - **Capping Pile-ups:** `116` rows (`13.02%`) sit at the upper `Fare` cap (`2.0316`), while `Age` has `24` rows at the lower cap (`-2.1996`) and `42` rows at the upper cap (`2.1102`). `15` rows share the minimum `Fare` (`-1.1747`, `$0` tickets).
  - **Discrete Outliers & Duplicates:** `SibSp` retains `46` IQR outliers (`5.16%`, up to `8`) and `Parch` retains `213` non-zero values (`23.91%`, up to `6`, since `Q1 = Q3 = 0`). Dropping identifier columns leaves `129` duplicate feature rows (`14.48%`).
  - **Multicollinearity:** `Sex_female` vs. `Sex_male` (`r = -1.0000`) and `Embarked_C` vs. `Embarked_S` (`r = -0.7827`) reflect one-hot dummy redundancy; drop one reference level per categorical group for linear/logistic models.

---

## Generated Files

| Artifact | Description |
| :--- | :--- |
| `eda.py` | Complete modular EDA script (`pandas`, `matplotlib`, `seaborn`) |
| `eda_summary_report.txt` | Shape, `df.info()`, missingness, mean, median, std, min, quartiles, max, IQR, skewness, kurtosis |
| `eda_findings.txt` | Automated skewness, correlation, anomaly/outlier, trend, and feature-inference summary |
| `histograms.png` | Histograms + KDE curves for all 11 numeric features |
| `boxplots.png` | Boxplots for `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`, and `Fare` by `Survived` |
| `correlation_heatmap.png` | Annotated `11 × 11` Pearson correlation matrix heatmap |
| `pairplot.png` | Feature relationship pairplot colored by `Survived` |
| `survival_patterns.png` | Survival rate breakdowns across `Pclass × Sex`, `Embarked`, `FamilySize`, and `Age` |

---

## How to Run

### 1. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### 2. Run Preprocessing (Task 1) & EDA (Task 2)

```bash
python preprocess.py
python eda.py
```

Optional CLI flags for `eda.py`:

```bash
python eda.py --input cleaned_titanic.csv --output-dir .
```

---

## Task 2 Interview Questions & Answers

### 1. What is the purpose of Exploratory Data Analysis (EDA)?
EDA is the systematic investigation of a dataset before modeling to understand feature distributions, central tendencies, spread, relationships, and data-quality issues (missingness, duplicates, skewness, outliers, and preprocessing artifacts). It guides feature engineering (e.g., creating `FamilySize` from `SibSp + Parch + 1`), metric selection (e.g., F1/ROC-AUC for imbalanced `Survived` classes), and appropriate model families.

### 2. How do boxplots help in identifying outliers?
Boxplots summarize the five-number summary (`min`, `Q1`, `median`, `Q3`, `max`) and draw whiskers extending to `Q1 - 1.5 × IQR` and `Q3 + 1.5 × IQR` (or the furthest non-outlier points within those fences). Points plotted beyond the whiskers are immediately flagged as IQR outliers—for example, `SibSp` values of `3` to `8` (`46` rows) and non-zero `Parch` values (`213` rows where `IQR = 0`), while `Age` and `Fare` show flat whisker boundaries where Task 1 capping clamped extreme points.

### 3. What is the difference between correlation and causation?
**Correlation** quantifies the strength and direction of a statistical association between two variables (e.g., Pearson `r` measures linear association), whereas **causation** means a change in one variable directly produces a change in another. In `cleaned_titanic.csv`, `Embarked_C` correlates positively with `Survived` (`r = +0.1682`, `55.36%` survival), not because boarding in Cherbourg caused survival, but because Cherbourg passengers were disproportionately 1st-class (`mean Pclass = 1.89`) who paid higher fares and had better lifeboat access.

### 4. Why do we check skewness, and how does it affect machine learning models?
Skewness measures distribution asymmetry. Highly skewed features (such as `SibSp` at `+3.70`, `Parch` at `+2.75`, and `Fare` at `+1.08`) concentrate most observations in a narrow region with a long tail, which can distort mean/variance estimates, pull linear decision boundaries toward extreme values, and hurt distance-based or linear models (`Linear/Logistic Regression`, `k-NN`, `SVM`, neural networks). Checking skewness tells us when to apply transformations (`log1p`, Box-Cox/Yeo-Johnson) or prefer skew-robust tree-based models (`Random Forest`, `XGBoost`).

### 5. What is multicollinearity, and how can a correlation heatmap detect it?
Multicollinearity occurs when two or more independent features are strongly correlated, making regression coefficients unstable and inflating variance (`VIF`). A correlation heatmap highlights pairs with `|r|` near `1.0` in saturated red or blue—in `cleaned_titanic.csv`, `Sex_female` and `Sex_male` have `r = -1.00`, `Embarked_C` and `Embarked_S` have `r = -0.78`, and `Pclass` and `Fare` have `r = -0.72`. Dropping one redundant dummy column per one-hot group (`drop="first"`) resolves exact dummy-variable collinearity.

### 6. How do pairplots help during exploratory analysis?
A pairplot displays univariate distributions along the diagonal and bivariate scatterplots across all feature pairs off-diagonal, optionally colored by the target (`hue="Survived"`). This makes it easy to spot non-linear relationships, clusters, boundary capping (visible as horizontal/vertical lines at the `Age` and `Fare` caps), and which feature combinations cleanly separate classes (such as `Sex_female` and `Pclass` vs. `Fare`).

### 7. Why did `Age` show a weak linear correlation with `Survived` (`r = -0.06`) even though children had priority during evacuation?
Pearson correlation only captures **monotonic linear** relationships. In `cleaned_titanic.csv`, `Age` has a non-linear relationship with survival (young children survived at higher rates while middle-aged adults had lower survival), and `202` rows (`22.67%`) were compressed onto the exact median `Age` during Task 1 imputation—both of which attenuate the global linear correlation `r`.
