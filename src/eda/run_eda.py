import json
import logging
from .utils import (
    load_cleaned_data,
    prepare_dataframe,
    REPORT_DIR,
    PROCESSED_DIR,
    ensure_output_dirs,
)
from .univariate import run_univariate_analysis
from .bivariate import run_bivariate_analysis
from .correlation import run_correlation_analysis
from .chi_square import run_chi_square_tests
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


def perform_eda(cleaned_df, log_fn=None):
    """
    Run all EDA activities on the cleaned dataframe with step-by-step logging.
    """
    log = log_fn or logger.info
    ensure_output_dirs()
    df = prepare_dataframe(cleaned_df)

    univariate_charts = run_univariate_analysis(df)
    log(f"EDA Step 1/8: Univariate analysis completed ({len(univariate_charts)} charts)")

    bivariate_charts = run_bivariate_analysis(df)
    log(f"EDA Step 2/8: Bivariate analysis completed ({len(bivariate_charts)} charts)")

    run_correlation_analysis(df)
    log("EDA Step 3/8: Correlation analysis completed (Pearson + Cramer's V)")

    chi_square_results = run_chi_square_tests(df)
    sig_count = sum(1 for r in chi_square_results if r["significant"])
    log(
        f"EDA Step 4/8: Chi-Square test completed "
        f"({sig_count}/{len(chi_square_results)} features significant at alpha=0.05)"
    )

    binned_df = add_tenure_groups(df)
    binned_df.to_csv(PROCESSED_DIR / "eda_binned_data.csv", index=False)
    log("EDA Step 5/8: Binning completed (TenureGroup created -> eda_binned_data.csv)")

    encode_features(binned_df)
    log("EDA Step 6/8: Feature encoding completed (-> eda_encoded_data.csv)")

    mi_importance = calculate_mutual_information(df)
    log(
        f"EDA Step 7/8: Mutual Information feature importance completed "
        f"(top={mi_importance.iloc[0]['Feature']})"
    )

    tree_importance = calculate_tree_feature_importance(df)
    log(
        f"EDA Step 8/8: Tree feature importance completed "
        f"(DT_acc={tree_importance['decision_tree_accuracy']}, "
        f"RF_acc={tree_importance['random_forest_accuracy']})"
    )

    churn_counts = df["Churn"].value_counts(dropna=False).to_dict()
    summary = {
        "records": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "churn_counts": {str(k): int(v) for k, v in churn_counts.items()},
        "univariate_chart_count": len(univariate_charts),
        "bivariate_chart_count": len(bivariate_charts),
        "chi_square_tests": chi_square_results,
        "top_10_features_by_mutual_information": mi_importance.head(10).to_dict(
            orient="records"
        ),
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
            "chi_square_report": "outputs/reports/chi_square_report.json",
            "feature_importance_report": "outputs/reports/feature_importance.json",
            "tree_feature_importance_report": "outputs/reports/tree_feature_importance.json",
        },
    }
    with open(REPORT_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    return summary


def run():
    df = load_cleaned_data()
    return perform_eda(df)


def main():
    return run()


if __name__ == "__main__":
    run()