import pandas as pd
from pathlib import Path

# File paths
RAW_PATH = Path(
    "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

OUTPUT_PATH = Path(
    "data/processed/cleaned_data.csv"
)


def clean_data():

    print("\n========== DATA CLEANING STARTED ==========")

    # Step 1: Load original dataset
    df = pd.read_csv(RAW_PATH)

    # Dynamically calculate original record count
    original_records = len(df)

    print("\nOriginal Dataset Shape:", df.shape)

    # Step 2: Convert TotalCharges into numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Step 3: Check duplicates
    duplicates = df.duplicated().sum()

    print("\nDuplicate Records Before Cleaning:", duplicates)

    df = df.drop_duplicates()

    # Step 4: Check missing values
    print("\nMissing Values Before Imputation:")
    print(df.isnull().sum())

    missing_before = df["TotalCharges"].isnull().sum()

    # Step 5: Calculate median
    median_value = df["TotalCharges"].median()

    print("\nTotalCharges Median:", median_value)

    # Step 6: Apply median imputation
    df["TotalCharges"] = df["TotalCharges"].fillna(
        median_value
    )

    # Step 7: Verify missing values
    missing_after = df.isnull().sum().sum()

    print("\nMissing Values After Imputation:", missing_after)

    # Step 8: Save cleaned dataset
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # Step 9: Display cleaning summary
    print("\n========== CLEANING SUMMARY ==========")

    print("Original Records:", original_records)
    print("Final Records:", len(df))
    print("Missing Values Handled:", missing_before)
    print("Remaining Missing Values:", missing_after)
    print("Final Dataset Shape:", df.shape)

    print("\nCleaned Dataset Saved Successfully!")
    print("Output Location:", OUTPUT_PATH)

    return df


if __name__ == "__main__":
    clean_data()