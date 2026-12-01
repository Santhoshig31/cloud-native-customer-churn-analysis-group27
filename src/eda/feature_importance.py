import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from .utils import CHART_DIR, REPORT_DIR, ensure_output_dirs
from .encoding import encode_features

def calculate_mutual_information(df):
    ensure_output_dirs()
    encoded = encode_features(df)
    y = encoded["Churn"].astype(int)
    X = encoded.drop(columns=["Churn"])
    if X.empty:
        raise ValueError("No predictor columns available for feature importance.")
    scores = mutual_info_classif(X, y, random_state=42, discrete_features="auto")
    result = pd.DataFrame({"Feature": X.columns, "MutualInformation": scores})
    result = result.sort_values("MutualInformation", ascending=False)
    result.to_csv(REPORT_DIR / "feature_importance.csv", index=False)
    with open(REPORT_DIR / "feature_importance.json", "w", encoding="utf-8") as f:
        json.dump(result.to_dict(orient="records"), f, indent=4)

    top = result.head(20).sort_values("MutualInformation")
    plt.figure(figsize=(10, max(6, len(top) * 0.35)))
    plt.barh(top["Feature"], top["MutualInformation"])
    plt.xlabel("Mutual Information")
    plt.ylabel("Feature")
    plt.title("Top 20 Features – Mutual Information")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "mutual_information_feature_importance.png", dpi=150)
    plt.close()
    return result
