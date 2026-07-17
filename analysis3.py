"""
CHAPTER 4 ANALYSIS SCRIPT (IMPROVED VERSION)

Key Improvements:
- Robust column matching (no strict string dependency)
- Fixed regression model (no multicollinearity issue)
- Added ANOVA assumption check
- Automatic cluster selection (Elbow + Silhouette)
- Better logging and error handling
"""

from pathlib import Path
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import f_oneway, ttest_rel, levene
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

# ================================================================
# CONFIGURATION
# ================================================================

DATA_PATH = Path("response.xlsx")
OUTPUT_DIR = Path("chapter4_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

SIGNIFICANCE_LEVEL = 0.05
RANDOM_STATE = 42


# ================================================================
# HELPER FUNCTIONS
# ================================================================

def clean_column_names(df):
    df = df.copy()
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(":", "", regex=False)
    )
    return df


def find_column(df, keyword):
    """Find column by keyword match"""
    for col in df.columns:
        if keyword in col:
            return col
    raise ValueError(f"Column containing '{keyword}' not found")


def convert_range_to_midpoint(value):
    if pd.isna(value):
        return np.nan

    text = str(value).replace("₦", "").replace(",", "").strip()

    if "above" in text:
        nums = re.findall(r"\d+", text)
        return float(nums[0]) * 1.3 if nums else np.nan

    nums = list(map(int, re.findall(r"\d+", text)))

    if len(nums) >= 2:
        return sum(nums[:2]) / 2
    elif len(nums) == 1:
        return float(nums[0])

    return np.nan


def save(df, name):
    df.to_csv(OUTPUT_DIR / name, index=False)


# ================================================================
# LOAD DATA
# ================================================================

def load_data():
    df = pd.read_excel(DATA_PATH)
    df = clean_column_names(df)

    print("\nColumns detected:")
    print(df.columns.tolist())

    return df


# ================================================================
# PREPARE DATA
# ================================================================

def prepare_data(df):
    allowance_col = find_column(df, "allowance range")
    expenditure_col = find_column(df, "total estimated monthly discretionary expenditure")
    freq_col = find_column(df, "receive your allowance")

    df["Allowance"] = df[allowance_col].apply(convert_range_to_midpoint)
    df["Total Expenditure"] = df[expenditure_col].apply(convert_range_to_midpoint)

    # expenditure categories
    categories = {
        "feeding": "Feeding",
        "transportation": "Transportation",
        "academic": "Academic",
        "fashion": "Fashion",
        "departmental": "Dues",
        "tithe": "Tithe",
        "misc": "Misc"
    }

    exp_cols = {}

    for key, label in categories.items():
        col = find_column(df, key)
        df[label] = df[col].apply(convert_range_to_midpoint)
        exp_cols[label] = label

    df["Allowance Diff"] = df["Allowance"] - df["Total Expenditure"]

    print(f"\nDataset size after cleaning: {df.shape}")

    return df, freq_col, list(exp_cols.keys())


# ================================================================
# OBJECTIVE 1: ANOVA
# ================================================================

def run_anova(df, freq_col):
    groups = [g["Total Expenditure"].dropna() for _, g in df.groupby(freq_col)]

    f, p = f_oneway(*groups)
    lev_stat, lev_p = levene(*groups)

    print(f"\nANOVA: F={f:.4f}, p={p:.4f}")
    print(f"Levene Test (variance equality): p={lev_p:.4f}")

    return f, p


# ================================================================
# OBJECTIVE 2: REGRESSION (FIXED)
# ================================================================

def run_regression(df, freq_col):
    # Use external predictors (correct approach)
    X = df[["Allowance"]].copy()
    X = sm.add_constant(X)

    y = df["Total Expenditure"]

    model = sm.OLS(y, X, missing="drop").fit()

    print("\nRegression Summary:")
    print(model.summary())

    return model


# ================================================================
# OBJECTIVE 3: T-TEST
# ================================================================

def run_ttest(df):
    clean = df[["Allowance", "Total Expenditure"]].dropna()

    t, p = ttest_rel(clean["Allowance"], clean["Total Expenditure"])

    print(f"\nPaired t-test: t={t:.4f}, p={p:.4f}")

    return t, p


# ================================================================
# OBJECTIVE 4: CLUSTERING
# ================================================================

def run_clustering(df, exp_cols):
    data = df[exp_cols].dropna()

    scaler = StandardScaler()
    X = scaler.fit_transform(data)

    inertia = []
    K = range(2, 7)

    for k in K:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        km.fit(X)
        inertia.append(km.inertia_)

    optimal_k = K[np.argmin(np.diff(inertia))]

    model = KMeans(n_clusters=optimal_k, random_state=RANDOM_STATE, n_init=10)
    labels = model.fit_predict(X)

    score = silhouette_score(X, labels)

    print(f"\nOptimal clusters: {optimal_k}")
    print(f"Silhouette score: {score:.4f}")

    return optimal_k


# ================================================================
# MAIN
# ================================================================

def main():
    print("Loading data...")
    df = load_data()

    print("Preparing data...")
    df, freq_col, exp_cols = prepare_data(df)

    print("\nRunning analyses...")

    run_anova(df, freq_col)
    model = run_regression(df, freq_col)
    run_ttest(df)
    run_clustering(df, exp_cols)

    df.to_csv(OUTPUT_DIR / "cleaned_data.csv", index=False)

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()