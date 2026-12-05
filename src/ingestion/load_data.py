"""
load_data.py -- Task 1a: Data Ingestion
=======================================
Loads the raw Telco Customer Churn dataset from data/raw/, validates
that required columns exist, and returns the raw DataFrame.

Runnable standalone:
    python -m src.ingestion.load_data
"""

import logging
from pathlib import Path
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("ingestion.load_data")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

REQUIRED_COLUMNS = {
    "customerID",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
}


def load_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco Customer Churn CSV and verify core schema."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    logger.info(
        "Data ingestion successful | source=%s | rows=%d | cols=%d",
        csv_path.name,
        df.shape[0],
        df.shape[1],
    )
    return df


def run(path: Path | str = DATA_PATH) -> dict:
    """Dual-mode entry point for standalone execution and Prefect tasks."""
    df = load_data(path)
    return {
        "source": str(Path(path)),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
    }


if __name__ == "__main__":
    summary = run()
    logger.info("Ingestion summary: %s", summary)