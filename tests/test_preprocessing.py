
import pandas as pd
from pathlib import Path

CLEANED_PATH = Path("data/processed/cleaned_data.csv")
NORMALIZED_PATH = Path("data/processed/normalized_data.csv")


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

    columns = ["tenure", "MonthlyCharges", "TotalCharges"]

    for column in columns:
        assert df[column].min() >= 0
        assert df[column].max() <= 1
