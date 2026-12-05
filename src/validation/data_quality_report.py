"""
data_quality_report.py -- Task 4: Automated Data Quality Validation
===================================================================
Validates the cleaned and normalized datasets and writes a structured
JSON quality report to outputs/reports/data_quality_report.json.

Runnable standalone:
    python -m src.validation.data_quality_report
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("validation.data_quality_report")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEANED_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"
NORMALIZED_PATH = PROJECT_ROOT / "data" / "processed" / "normalized_data.csv"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "reports" / "data_quality_report.json"

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


def generate_quality_report(
    cleaned_path: Path | str = CLEANED_PATH,
    normalized_path: Path | str = NORMALIZED_PATH,
    output_path: Path | str = OUTPUT_PATH,
) -> dict:
    """Run data quality checks on cleaned & normalized data and save JSON report."""
    logger.info("========== DATA QUALITY VALIDATION STARTED ==========")

    cleaned_file = Path(cleaned_path)
    if not cleaned_file.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {cleaned_file}")

    df = pd.read_csv(cleaned_file)

    total_missing = int(df.isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    valid_churn = set(df["Churn"].unique()).issubset({"Yes", "No"})

    normalization_checks = {}
    normalization_passed = True
    norm_file = Path(normalized_path)

    if norm_file.exists():
        norm_df = pd.read_csv(norm_file)
        for col in NUMERIC_COLUMNS:
            col_min = float(norm_df[col].min())
            col_max = float(norm_df[col].max())
            in_bounds = (col_min >= 0.0) and (col_max <= 1.0)
            normalization_checks[col] = {
                "min": round(col_min, 4),
                "max": round(col_max, 4),
                "within_0_1": in_bounds,
            }
            if not in_bounds:
                normalization_passed = False
    else:
        normalization_passed = False
        logger.warning("Normalized dataset not found at %s", norm_file)

    all_passed = (
        total_missing == 0
        and duplicate_rows == 0
        and valid_churn
        and normalization_passed
    )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "quality_status": "PASS" if all_passed else "FAIL",
        "total_records": int(len(df)),
        "total_columns": int(len(df.columns)),
        "duplicate_records": duplicate_rows,
        "total_missing_values": total_missing,
        "missing_values": {col: int(val) for col, val in df.isnull().sum().items()},
        "data_types": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "churn_distribution": {
            str(k): int(v) for k, v in df["Churn"].value_counts().items()
        },
        "checks": {
            "no_missing_values": total_missing == 0,
            "no_duplicate_records": duplicate_rows == 0,
            "valid_churn_labels": valid_churn,
            "normalization_in_0_1": normalization_passed,
        },
        "normalization_bounds": normalization_checks,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    logger.info(
        "Quality report generated | status=%s | records=%d | missing=%d | duplicates=%d | saved=%s",
        report["quality_status"],
        report["total_records"],
        total_missing,
        duplicate_rows,
        out_file,
    )
    return report


def run() -> dict:
    """Dual-mode entry point for standalone execution and Prefect tasks."""
    return generate_quality_report()


if __name__ == "__main__":
    run()