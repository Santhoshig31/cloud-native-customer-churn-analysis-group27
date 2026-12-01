
import pandas as pd
from pathlib import Path

# Dataset location
DATA_PATH = Path(
    "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)


def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("DATA INGESTION SUCCESSFUL")
    print("-------------------------")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    return df


if __name__ == "__main__":

    data = load_data()

    print("\nFirst 5 records:")
    print(data.head())
