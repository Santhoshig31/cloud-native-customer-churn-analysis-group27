import json
import logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from .utils import CHART_DIR, REPORT_DIR, ensure_output_dirs
from .encoding import encode_features

logger = logging.getLogger("eda.feature_importance")


def calculate_mutual_information(df):
    """Filter-based feature importance using Mutual Information."""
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
    plt.barh(top["Feature"], top["MutualInformation"], color="steelblue")
    plt.xlabel("Mutual Information")
    plt.ylabel("Feature")
    plt.title("Top 20 Features – Mutual Information")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "mutual_information_feature_importance.png", dpi=150)
    plt.close()
    return result


def _save_tree_plot(importances: pd.Series, title: str, filename: str) -> str:
    """Save horizontal bar chart of top 15 tree-based feature importances."""
    top = importances.head(15).sort_values()
    plt.figure(figsize=(10, max(6, len(top) * 0.35)))
    top.plot(kind="barh", color="teal")
    plt.title(title)
    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    path = CHART_DIR / filename
    plt.savefig(path, dpi=150)
    plt.close()
    return str(path)


def calculate_tree_feature_importance(df) -> dict:
    """
    Model-based feature importance using Decision Tree and Random Forest
    (mirrors 04_dataops_pipeline/tasks/FeatureImportanceMLAlgorithms.py).
    """
    ensure_output_dirs()
    encoded = encode_features(df)
    y = encoded["Churn"].astype(int)
    X = encoded.drop(columns=["Churn"])
    if X.empty:
        raise ValueError("No predictor columns available for tree feature importance.")

    # Safe split for both full dataset (7,043 rows) and small unit-test fixtures
    if len(X) >= 20 and y.nunique() > 1:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    else:
        X_train, X_test, y_train, y_test = X, X, y, y

    dt = DecisionTreeClassifier(random_state=42, max_depth=6)
    dt.fit(X_train, y_train)
    dt_acc = round(float(dt.score(X_test, y_test)), 4)
    dt_imp = pd.Series(dt.feature_importances_, index=X.columns).sort_values(ascending=False)

    rf = RandomForestClassifier(random_state=42, n_estimators=200, max_depth=8, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_acc = round(float(rf.score(X_test, y_test)), 4)
    rf_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

    dt_chart = _save_tree_plot(
        dt_imp, "Top 15 Features – Decision Tree Importance", "dt_feature_importance.png"
    )
    rf_chart = _save_tree_plot(
        rf_imp, "Top 15 Features – Random Forest Importance", "rf_feature_importance.png"
    )

    summary = {
        "decision_tree_accuracy": dt_acc,
        "decision_tree_top_feature": str(dt_imp.index[0]),
        "decision_tree_top_10": [
            {"Feature": str(k), "Importance": round(float(v), 4)}
            for k, v in dt_imp.head(10).items()
        ],
        "random_forest_accuracy": rf_acc,
        "random_forest_top_feature": str(rf_imp.index[0]),
        "random_forest_top_10": [
            {"Feature": str(k), "Importance": round(float(v), 4)}
            for k, v in rf_imp.head(10).items()
        ],
        "charts": {
            "decision_tree": dt_chart,
            "random_forest": rf_chart,
        },
    }

    with open(REPORT_DIR / "tree_feature_importance.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    logger.info(
        "Tree feature importance complete | DT acc=%.4f (top=%s) | RF acc=%.4f (top=%s)",
        dt_acc,
        summary["decision_tree_top_feature"],
        rf_acc,
        summary["random_forest_top_feature"],
    )
    return summary