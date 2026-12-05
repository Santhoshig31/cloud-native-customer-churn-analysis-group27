"""
clean_data.py -- Task 2: Data Cleaning & Imputation
===================================================
Scrubs the raw Telco Customer Churn dataset:
  1. Strips leading/trailing whitespace from object/string columns
  2. Converts TotalCharges to numeric (coercing blank strings to NaN)
  3. Removes exact duplicate rows and duplicate customerIDs
  4. Imputes missing numeric values using column medians
  5. Writes cleaned dataset to data/processed/cleaned_data.csv

Runnable standalone:
    python -m src.preprocessing.clean_data
"""

import logging
from pathlib import Path
import pandas as pd

from src.ingestion.load_data import load_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("preprocessing.clean_data")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"


def clean_data(
    input_path: Path | str = RAW_PATH,
    output_path: Path | str = OUTPUT_PATH,
) -> pd.DataFrame:
    """Clean raw churn data, impute numeric nulls, and persist cleaned CSV."""
    logger.info("========== DATA CLEANING STARTED ==========")

    df = load_data(input_path).copy()
    original_rows = len(df)

    # 1. Strip whitespace across string/object columns
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()

    # 2. Convert TotalCharges to numeric (blank strings become NaN)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # 3. Remove exact duplicates and duplicate customerIDs
    exact_dups = int(df.duplicated().sum())
    df = df.drop_duplicates()
    id_dups = int(df.duplicated(subset=["customerID"]).sum())
    df = df.drop_duplicates(subset=["customerID"], keep="first")
    logger.info("Duplicates removed | exact=%d | duplicate_customerID=%d", exact_dups, id_dups)

    # 4. Median imputation for all numeric columns with missing values
    numeric_cols = df.select_dtypes(include="number").columns
    missing_before = int(df.isnull().sum().sum())

    for col in numeric_cols:
        null_count = int(df[col].isnull().sum())
        if null_count > 0:
            median_val = float(df[col].median())
            df[col] = df[col].fillna(median_val)
            logger.info("Imputed '%s' | filled=%d | median=%.4f", col, null_count, median_val)

    missing_after = int(df.isnull().sum().sum())

    # 5. Save cleaned dataset
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)

    logger.info(
        "Cleaning complete | original=%d | final=%d | missing_before=%d | missing_after=%d | saved=%s",
        original_rows,
        len(df),
        missing_before,
        missing_after,
        out_file,
    )
    return df


def run() -> dict:
    """Dual-mode entry point returning structured metrics for Prefect tasks."""
    df = clean_data()
    return {
        "output_path": str(OUTPUT_PATH),
        "records": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values_remaining": int(df.isnull().sum().sum()),
        "duplicate_records_remaining": int(df.duplicated().sum()),
    }


if __name__ == "__main__":
    summary = run()
    logger.info("Cleaning task summary: %s", summary)