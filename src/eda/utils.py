from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHART_DIR = PROJECT_ROOT / "outputs" / "visualizations"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

def ensure_output_dirs():
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def load_cleaned_data(path=None):
    csv_path = Path(path) if path else PROCESSED_DIR / "cleaned_data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {csv_path}. Run Member 1 preprocessing first."
        )
    df = pd.read_csv(csv_path)
    if "Churn" not in df.columns:
        raise ValueError("Expected target column 'Churn' was not found.")
    return df

def prepare_dataframe(df):
    """Return a safe copy with numeric columns interpreted correctly."""
    data = df.copy()
    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
        if data["TotalCharges"].isna().any():
            data["TotalCharges"] = data["TotalCharges"].fillna(data["TotalCharges"].median())
    for col in ["tenure", "MonthlyCharges", "SeniorCitizen"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data
