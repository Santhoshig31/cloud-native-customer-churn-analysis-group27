import json
import logging
from .utils import load_cleaned_data, prepare_dataframe, REPORT_DIR, PROCESSED_DIR, ensure_output_dirs
from .univariate import run_univariate_analysis
from .bivariate import run_bivariate_analysis
from .correlation import run_correlation_analysis
from .binning import add_tenure_groups
from .encoding import encode_features
from .feature_importance import (
    calculate_mutual_information,
    calculate_tree_feature_importance,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("eda.run_eda")


def perform_eda(cleaned_df):
    """
    Run all EDA activities on the cleaned dataframe.
    Returns a dictionary of generated output locations and summary information.
    """
    ensure_output_dirs()
    df = prepare_dataframe(cleaned_df)

    univariate_charts = run_univariate_analysis(df)
    bivariate_charts = run_bivariate_analysis(df)
    run_correlation_analysis(df)

    binned_df = add_tenure_groups(df)
    binned_df.to_csv(PROCESSED_DIR / "eda_binned_data.csv", index=False)

    encode_features(binned_df)
    mi_importance = calculate_mutual_information(df)
    tree_importance = calculate_tree_feature_importance(df)

    churn_counts = df["Churn"].value_counts(dropna=False).to_dict()
    summary = {
        "records": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "churn_counts": {str(k): int(v) for k, v in churn_counts.items()},
        "univariate_chart_count": len(univariate_charts),
        "bivariate_chart_count": len(bivariate_charts),
        "top_10_features_by_mutual_information": mi_importance.head(10).to_dict(orient="records"),
        "tree_feature_importance": {
            "decision_tree_accuracy": tree_importance["decision_tree_accuracy"],
            "decision_tree_top_feature": tree_importance["decision_tree_top_feature"],
            "random_forest_accuracy": tree_importance["random_forest_accuracy"],
            "random_forest_top_feature": tree_importance["random_forest_top_feature"],
        },
        "outputs": {
            "univariate_charts": univariate_charts,
            "bivariate_charts": bivariate_charts,
            "encoded_dataset": "data/processed/eda_encoded_data.csv",
            "binned_dataset": "data/processed/eda_binned_data.csv",
            "correlation_report": "outputs/reports/correlation_report.json",
            "feature_importance_report": "outputs/reports/feature_importance.json",
            "tree_feature_importance_report": "outputs/reports/tree_feature_importance.json",
        },
    }
    with open(REPORT_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    logger.info(
        "EDA completed | rows=%d | cols=%d | univariate=%d | bivariate=%d | DT_acc=%.4f | RF_acc=%.4f",
        df.shape[0],
        df.shape[1],
        len(univariate_charts),
        len(bivariate_charts),
        tree_importance["decision_tree_accuracy"],
        tree_importance["random_forest_accuracy"],
    )
    return summary


def run():
    """Dual-mode entry point for standalone execution and Prefect tasks."""
    df = load_cleaned_data()
    return perform_eda(df)


def main():
    return run()


if __name__ == "__main__":
    run()