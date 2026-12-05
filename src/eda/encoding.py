import pandas as pd
from .utils import PROCESSED_DIR, ensure_output_dirs


def encode_features(df):
    """
    One-hot encode categorical predictors and map Churn to 0/1.
    customerID is excluded because it is an identifier, not a predictive feature.
    """
    ensure_output_dirs()
    data = df.copy()
    if "Churn" not in data.columns:
        raise ValueError("Column 'Churn' is required for encoding.")

    data["Churn"] = data["Churn"].astype(str).str.strip().map({"No": 0, "Yes": 1})
    if data["Churn"].isna().any():
        raise ValueError("Churn must contain only 'Yes' and 'No' values.")

    data = data.drop(columns=["customerID"], errors="ignore")
    categorical = data.select_dtypes(
        include=["object", "string", "str", "category", "bool"]
    ).columns.tolist()
    categorical = [c for c in categorical if c != "Churn"]
    encoded = pd.get_dummies(
        data, columns=categorical, drop_first=False, dtype=int
    )
    encoded.to_csv(PROCESSED_DIR / "eda_encoded_data.csv", index=False)
    return encoded