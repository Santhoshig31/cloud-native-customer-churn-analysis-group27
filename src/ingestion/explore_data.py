
from src.ingestion.load_data import load_data
import pandas as pd


def explore_data():

    df = load_data()

    print("\n========== DATASET INFORMATION ==========")

    # Dataset dimensions
    print("\nDataset Shape:")
    print(df.shape)

    # Column names
    print("\nColumn Names:")
    print(df.columns.tolist())

    # Convert TotalCharges to numeric for proper inspection
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Data types
    print("\nCorrected Data Types:")
    print(df.dtypes)

    # Dataset information
    print("\nDataset Information:")
    df.info()

    # Statistical summary
    print("\nStatistical Summary:")
    print(df.describe(include="all"))

    # Missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    print(
        "\nTotal Missing Values:",
        df.isnull().sum().sum()
    )

    # Duplicate records
    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    # Churn distribution
    print("\nChurn Distribution:")
    print(df["Churn"].value_counts())

    print("\nChurn Percentage:")
    print(
        df["Churn"].value_counts(normalize=True) * 100
    )

    # Numerical columns
    print("\nNumerical Columns:")
    print(
        df.select_dtypes(include="number").columns.tolist()
    )

    # Categorical columns
    print("\nCategorical Columns:")
    print(
        df.select_dtypes(include=["str", "object"]).columns.tolist()
    )

    # Unique customer IDs
    print("\nUnique Customer IDs:")
    print(df["customerID"].nunique())


if __name__ == "__main__":
    explore_data()
