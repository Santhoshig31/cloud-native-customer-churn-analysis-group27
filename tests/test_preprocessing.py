import json
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"
NORMALIZED_PATH = PROJECT_ROOT / "data" / "processed" / "normalized_data.csv"
QUALITY_REPORT_PATH = PROJECT_ROOT / "outputs" / "reports" / "data_quality_report.json"


def test_cleaned_file_exists():
    assert CLEANED_PATH.exists()


def test_normalized_file_exists():
    assert NORMALIZED_PATH.exists()


def test_no_missing_values():
    df = pd.read_csv(CLEANED_PATH)
    assert df.isnull().sum().sum() == 0


def test_no_duplicate_records():
    df = pd.read_csv(CLEANED_PATH)
    assert df.duplicated().sum() == 0


def test_churn_values():
    df = pd.read_csv(CLEANED_PATH)
    assert set(df["Churn"].unique()).issubset({"Yes", "No"})


def test_normalized_values():
    df = pd.read_csv(NORMALIZED_PATH)
    for column in ["tenure", "MonthlyCharges", "TotalCharges"]:
        assert df[column].min() >= 0.0
        assert df[column].max() <= 1.0


def test_quality_report_passed():
    assert QUALITY_REPORT_PATH.exists()
    report = json.loads(QUALITY_REPORT_PATH.read_text(encoding="utf-8"))
    assert report["quality_status"] == "PASS"