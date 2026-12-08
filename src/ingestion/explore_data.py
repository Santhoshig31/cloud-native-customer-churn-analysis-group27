"""
explore_data.py -- Task 1b: Initial Data Profiling (Basic Stats)
================================================================
Profiles the raw Telco Customer Churn dataset before cleaning:
shape, data types, summary statistics, missing values, duplicates,
and target (Churn) class balance.

Runnable standalone:
    python -m src.ingestion.explore_data
"""

import json
import logging
from pathlib import Path
import pandas as pd

from src.ingestion.load_data import load_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("ingestion.explore_data")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILE_REPORT_PATH = PROJECT_ROOT / "outputs" / "reports" / "raw_data_profile.json"


def explore_data(df: pd.DataFrame | None = None, save_report: bool = True) -> dict:
    """Compute and log initial profiling stats on the raw dataset."""
    if df is None:
        df = load_data()

    working_df = df.copy()

    # Coerce TotalCharges to numeric to expose hidden blank-string missing values
    working_df["TotalCharges"] = pd.to_numeric(
        working_df["TotalCharges"].astype(str).str.strip(),
        errors="coerce",
    )

    missing_per_col = working_df.isnull().sum()
    numeric_cols = working_df.select_dtypes(include="number").columns.tolist()
    categorical_cols = working_df.select_dtypes(exclude="number").columns.tolist()

    churn_counts = working_df["Churn"].value_counts(dropna=False).to_dict()
    churn_pct = (working_df["Churn"].value_counts(normalize=True) * 100).round(2).to_dict()

    profile = {
        "rows": int(working_df.shape[0]),
        "columns": int(working_df.shape[1]),
        "unique_customer_ids": int(working_df["customerID"].nunique()),
        "duplicate_rows": int(working_df.duplicated().sum()),
        "total_missing_values": int(missing_per_col.sum()),
        "missing_by_column": {col: int(cnt) for col, cnt in missing_per_col.items() if cnt > 0},
        "data_types": working_df.dtypes.astype(str).to_dict(),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "churn_distribution": {str(k): int(v) for k, v in churn_counts.items()},
        "churn_percentage": {str(k): float(v) for k, v in churn_pct.items()},
        "numeric_summary": working_df[numeric_cols].describe().round(3).to_dict(),
    }

    logger.info("Raw Dataset Shape: %d rows x %d columns", profile["rows"], profile["columns"])
    logger.info("Data Types:\n%s", working_df.dtypes.to_string())
    logger.info("Numeric Summary Statistics:\n%s", working_df[numeric_cols].describe().to_string())
    logger.info("Missing Values (total=%d): %s", profile["total_missing_values"], profile["missing_by_column"])
    logger.info("Duplicate Rows: %d | Churn Distribution: %s", profile["duplicate_rows"], profile["churn_percentage"])

    if save_report:
        PROFILE_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(PROFILE_REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(profile, f, indent=4)
        logger.info("Saved raw data profile report to %s", PROFILE_REPORT_PATH)

    return profile


def run() -> dict:
    """Dual-mode entry point for standalone execution and Prefect tasks."""
    return explore_data()


if __name__ == "__main__":
    run()