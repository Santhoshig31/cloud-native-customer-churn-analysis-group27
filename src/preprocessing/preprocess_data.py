
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path

# Input and output paths
INPUT_PATH = Path(
    "data/processed/cleaned_data.csv"
)

OUTPUT_PATH = Path(
    "data/processed/normalized_data.csv"
)

# Numerical columns
NUMERIC_COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]


def preprocess_data():

    print("\n========== DATA PREPROCESSING STARTED ==========")

    # Step 1: Load cleaned dataset
    df = pd.read_csv(INPUT_PATH)

    print("\nOriginal Dataset Shape:", df.shape)

    # Step 2: Check numerical columns
    print("\nNumerical Columns Before Scaling:")
    print(df[NUMERIC_COLUMNS].describe())

    # Step 3: Create a separate copy
    normalized_df = df.copy()

    # Step 4: Apply Min-Max Scaling
    scaler = MinMaxScaler()

    normalized_df[NUMERIC_COLUMNS] = scaler.fit_transform(
        normalized_df[NUMERIC_COLUMNS]
    )

    # Step 5: Verify normalized values
    print("\nMinimum Values After Scaling:")
    print(normalized_df[NUMERIC_COLUMNS].min())

    print("\nMaximum Values After Scaling:")
    print(normalized_df[NUMERIC_COLUMNS].max())

    # Step 6: Save normalized dataset
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    normalized_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n========== PREPROCESSING SUMMARY ==========")

    print("Original Records:", len(df))
    print("Normalized Records:", len(normalized_df))

    print("\nNormalized Data Preview:")
    print(normalized_df[NUMERIC_COLUMNS].head())

    print("\nNormalized Dataset Saved Successfully!")
    print("Output Location:", OUTPUT_PATH)

    return normalized_df


if __name__ == "__main__":
    preprocess_data()