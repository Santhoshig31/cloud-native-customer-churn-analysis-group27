import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from .utils import CHART_DIR, REPORT_DIR, ensure_output_dirs


def cramers_v(x, y):
    """Bias-corrected Cramer's V for two categorical series."""
    table = pd.crosstab(x, y)
    if table.empty or min(table.shape) < 2:
        return 0.0
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    if n <= 1:
        return 0.0
    phi2 = chi2 / n
    r, k = table.shape
    phi2_corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    return float(np.sqrt(phi2_corr / denom)) if denom > 0 else 0.0


def run_correlation_analysis(df):
    ensure_output_dirs()
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        pearson = df[numeric_cols].corr(method="pearson")
        pearson.to_csv(REPORT_DIR / "pearson_correlation.csv")
        plt.figure(figsize=(9, 7))
        sns.heatmap(pearson, annot=True, cmap="coolwarm", center=0, fmt=".2f")
        plt.title("Pearson Correlation – Numerical Features")
        plt.tight_layout()
        plt.savefig(CHART_DIR / "pearson_correlation_heatmap.png", dpi=150)
        plt.close()
    else:
        pearson = pd.DataFrame()

    categorical_cols = df.select_dtypes(
        include=["object", "string", "str", "category", "bool"]
    ).columns.tolist()
    categorical_cols = [c for c in categorical_cols if c != "customerID"]
    cramers = pd.DataFrame(index=categorical_cols, columns=categorical_cols, dtype=float)
    for col1 in categorical_cols:
        for col2 in categorical_cols:
            cramers.loc[col1, col2] = 1.0 if col1 == col2 else cramers_v(
                df[col1].fillna("Missing").astype(str),
                df[col2].fillna("Missing").astype(str),
            )
    if not cramers.empty:
        cramers.to_csv(REPORT_DIR / "cramers_v_correlation.csv")
        plt.figure(
            figsize=(
                max(9, len(categorical_cols) * 0.8),
                max(7, len(categorical_cols) * 0.65),
            )
        )
        sns.heatmap(cramers.astype(float), annot=True, cmap="YlGnBu", vmin=0, vmax=1, fmt=".2f")
        plt.title("Cramér's V – Categorical Features")
        plt.tight_layout()
        plt.savefig(CHART_DIR / "cramers_v_heatmap.png", dpi=150)
        plt.close()

    summary = {
        "pearson_numeric_columns": numeric_cols,
        "cramers_v_categorical_columns": categorical_cols,
        "pearson_matrix": pearson.round(4).to_dict() if not pearson.empty else {},
        "cramers_v_matrix": cramers.astype(float).round(4).to_dict() if not cramers.empty else {},
    }
    with open(REPORT_DIR / "correlation_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    return summary