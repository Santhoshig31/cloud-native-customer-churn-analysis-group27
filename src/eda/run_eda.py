import json
from .utils import load_cleaned_data, prepare_dataframe, REPORT_DIR, ensure_output_dirs
from .univariate import run_univariate_analysis
from .bivariate import run_bivariate_analysis
from .correlation import run_correlation_analysis
from .binning import add_tenure_groups
from .encoding import encode_features
from .feature_importance import calculate_mutual_information

def perform_eda(cleaned_df):
    """
    Run all EDA activities on Member 1's original-scale cleaned dataframe.
    Returns a dictionary of generated output locations and summary information.
    """
    ensure_output_dirs()
    df = prepare_dataframe(cleaned_df)

    univariate_charts = run_univariate_analysis(df)
    bivariate_charts = run_bivariate_analysis(df)
    correlations = run_correlation_analysis(df)

    binned_df = add_tenure_groups(df)
    binned_df.to_csv(
        __import__("pathlib").Path(__file__).resolve().parents[2]
        / "data" / "processed" / "eda_binned_data.csv", index=False
    )

    encoded_df = encode_features(binned_df)
    importance = calculate_mutual_information(df)

    churn_counts = df["Churn"].value_counts(dropna=False).to_dict()
    summary = {
        "records": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "churn_counts": {str(k): int(v) for k, v in churn_counts.items()},
        "univariate_chart_count": len(univariate_charts),
        "bivariate_chart_count": len(bivariate_charts),
        "top_10_features_by_mutual_information": importance.head(10).to_dict(orient="records"),
        "outputs": {
            "univariate_charts": univariate_charts,
            "bivariate_charts": bivariate_charts,
            "encoded_dataset": "data/processed/eda_encoded_data.csv",
            "binned_dataset": "data/processed/eda_binned_data.csv",
            "correlation_report": "outputs/reports/correlation_report.json",
            "feature_importance_report": "outputs/reports/feature_importance.json"
        }
    }
    with open(REPORT_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("EDA completed successfully.")
    print(f"Rows analysed: {df.shape[0]}")
    print(f"Columns analysed: {df.shape[1]}")
    print(f"Univariate charts: {len(univariate_charts)}")
    print(f"Bivariate charts: {len(bivariate_charts)}")
    print("Reports saved in outputs/reports/")
    print("Charts saved in outputs/visualizations/")
    return summary

def main():
    df = load_cleaned_data()
    perform_eda(df)

if __name__ == "__main__":
    main()
