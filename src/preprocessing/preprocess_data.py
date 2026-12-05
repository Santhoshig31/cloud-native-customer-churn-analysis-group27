"""
preprocess_data.py -- Task 3: Data Normalization (Min-Max Scaling)
==================================================================
Rescales numeric features (tenure, MonthlyCharges, TotalCharges) into
[0, 1] using MinMaxScaler and writes the result to
data/processed/normalized_data.csv.

Runnable standalone:
    python -m src.preprocessing.preprocess_data
"""

import logging
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("preprocessing.preprocess_data")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "normalized_data.csv"

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


def preprocess_data(
    input_path: Path | str = INPUT_PATH,
    output_path: Path | str = OUTPUT_PATH,
) -> pd.DataFrame:
    """Apply Min-Max normalization to numeric columns and save to CSV."""
    logger.info("========== DATA NORMALIZATION STARTED ==========")

    in_file = Path(input_path)
    if not in_file.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {in_file}. Run clean_data first."
        )

    df = pd.read_csv(in_file)
    missing_cols = [c for c in NUMERIC_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected numeric columns: {missing_cols}")

    normalized_df = df.copy()
    scaler = MinMaxScaler()
    normalized_df[NUMERIC_COLUMNS] = scaler.fit_transform(
        normalized_df[NUMERIC_COLUMNS]
    )

    for col in NUMERIC_COLUMNS:
        logger.info(
            "Normalized '%s' | raw=[%.2f, %.2f] -> scaled=[%.4f, %.4f]",
            col,
            df[col].min(),
            df[col].max(),
            normalized_df[col].min(),
            normalized_df[col].max(),
        )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    normalized_df.to_csv(out_file, index=False)

    logger.info(
        "Normalization complete | records=%d | saved=%s",
        len(normalized_df),
        out_file,
    )
    return normalized_df


def run() -> dict:
    """Dual-mode entry point returning structured metrics for Prefect tasks."""
    df = preprocess_data()
    return {
        "output_path": str(OUTPUT_PATH),
        "records": int(len(df)),
        "normalized_columns": NUMERIC_COLUMNS,
        "scaled_ranges": {
            col: [round(float(df[col].min()), 4), round(float(df[col].max()), 4)]
            for col in NUMERIC_COLUMNS
        },
    }


if __name__ == "__main__":
    summary = run()
    logger.info("Normalization task summary: %s", summary)