
import pandas as pd
import json
from pathlib import Path

INPUT_PATH = Path(
    "data/processed/cleaned_data.csv"
)

OUTPUT_PATH = Path(
    "outputs/reports/data_quality_report.json"
)


def generate_quality_report():

    df = pd.read_csv(INPUT_PATH)

    report = {
        "total_records": int(len(df)),

        "total_columns": int(len(df.columns)),

        "duplicate_records": int(
            df.duplicated().sum()
        ),

        "missing_values": {
            column: int(value)
            for column, value in df.isnull().sum().items()
        },

        "data_types": {
            column: str(dtype)
            for column, dtype in df.dtypes.items()
        },

        "churn_distribution": {
            str(key): int(value)
            for key, value in df["Churn"].value_counts().items()
        }
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w") as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("DATA QUALITY REPORT GENERATED")

    print(json.dumps(report, indent=4))

    return report


if __name__ == "__main__":
    generate_quality_report()
