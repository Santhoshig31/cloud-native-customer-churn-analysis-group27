import argparse
import json
import time
from prefect import flow, task, get_run_logger
from prefect.artifacts import create_markdown_artifact

from src.dataops.logging_config import configure_logging
from src.ingestion import load_data as ingestion_mod
from src.ingestion import explore_data as profiling_mod
from src.preprocessing import clean_data as cleaning_mod
from src.preprocessing import preprocess_data as normalization_mod
from src.validation import data_quality_report as quality_mod
from src.eda.utils import (
    load_cleaned_data,
    prepare_dataframe,
    REPORT_DIR,
    PROCESSED_DIR,
    ensure_output_dirs,
)
from src.eda.univariate import run_univariate_analysis
from src.eda.bivariate import run_bivariate_analysis
from src.eda.correlation import run_correlation_analysis
from src.eda.chi_square import run_chi_square_tests
from src.eda.binning import add_tenure_groups
from src.eda.encoding import encode_features
from src.eda.feature_importance import (
    calculate_mutual_information,
    calculate_tree_feature_importance,
)

file_logger = configure_logging()


def log_message(message: str) -> None:
    """Log to both Prefect Cloud UI and local file logger."""
    try:
        prefect_logger = get_run_logger()
        prefect_logger.info(message)
    except Exception:
        pass
    file_logger.info(message)


@task(name="Data Ingestion", retries=2, retry_delay_seconds=5)
def ingestion_task():
    start = time.time()
    log_message("Task 1/13: Data Ingestion started")
    res = ingestion_mod.run()
    log_message(
        f"Data Ingestion completed | rows={res.get('rows')} | cols={res.get('columns')} | "
        f"duration={round(time.time() - start, 2)}s"
    )
    return res


@task(name="Raw Data Profiling", retries=1, retry_delay_seconds=5)
def raw_profiling_task():
    start = time.time()
    log_message("Task 2/13: Raw Data Profiling (summary stats, dtypes, nulls) started")
    res = profiling_mod.run()
    log_message(
        f"Raw Data Profiling completed | missing={res.get('total_missing_values', 0)} | "
        f"duplicates={res.get('duplicate_rows', 0)} | duration={round(time.time() - start, 2)}s"
    )
    return res


@task(name="Data Cleaning", retries=1, retry_delay_seconds=5)
def cleaning_task():
    start = time.time()
    log_message("Task 3/13: Data Cleaning & Imputation started")
    res = cleaning_mod.run()
    log_message(
        f"Data Cleaning completed | records={res.get('records')} | "
        f"remaining_nulls={res.get('remaining_nulls', 0)} | duration={round(time.time() - start, 2)}s"
    )
    return res


@task(name="Data Normalization", retries=1, retry_delay_seconds=5)
def normalization_task():
    start = time.time()
    log_message("Task 4/13: Data Normalization (MinMaxScaler) started")
    res = normalization_mod.run()
    log_message(
        f"Data Normalization completed | records={res.get('records')} | "
        f"duration={round(time.time() - start, 2)}s"
    )
    return res


@task(name="Data Quality Validation", retries=1, retry_delay_seconds=5)
def validation_task():
    start = time.time()
    log_message("Task 5/13: Data Quality Validation started")
    report = quality_mod.run()
    log_message(
        f"Data Quality Validation completed | status={report.get('quality_status')} | "
        f"duration={round(time.time() - start, 2)}s"
    )
    return report


@task(name="Univariate Analysis", retries=1, retry_delay_seconds=5)
def univariate_task(df):
    start = time.time()
    log_message("Task 6/13: Univariate Analysis started")
    charts = run_univariate_analysis(df)
    log_message(
        f"Univariate Analysis completed | charts={len(charts)} | "
        f"duration={round(time.time() - start, 2)}s"
    )
    return charts


@task(name="Bivariate Analysis", retries=1, retry_delay_seconds=5)
def bivariate_task(df):
    start = time.time()
    log_message("Task 7/13: Bivariate Analysis started")
    charts = run_bivariate_analysis(df)
    log_message(
        f"Bivariate Analysis completed | charts={len(charts)} | "
        f"duration={round(time.time() - start, 2)}s"
    )
    return charts


@task(name="Correlation Analysis", retries=1, retry_delay_seconds=5)
def correlation_task(df):
    start = time.time()
    log_message("Task 8/13: Correlation Analysis (Pearson + Cramer's V) started")
    run_correlation_analysis(df)
    log_message(
        f"Correlation Analysis completed | duration={round(time.time() - start, 2)}s"
    )


@task(name="Chi-Square Independence Test", retries=1, retry_delay_seconds=5)
def chi_square_task(df):
    start = time.time()
    log_message("Task 9/13: Chi-Square Independence Test started")
    results = run_chi_square_tests(df)
    sig = sum(1 for r in results if r["significant"])
    log_message(
        f"Chi-Square Independence Test completed | significant={sig}/{len(results)} (alpha=0.05) | "
        f"duration={round(time.time() - start, 2)}s"
    )
    return results


@task(name="Feature Binning", retries=1, retry_delay_seconds=5)
def binning_task(df):
    start = time.time()
    log_message("Task 10/13: Feature Binning (TenureGroup) started")
    binned_df = add_tenure_groups(df)
    binned_df.to_csv(PROCESSED_DIR / "eda_binned_data.csv", index=False)
    log_message(
        f"Feature Binning completed | output=data/processed/eda_binned_data.csv | "
        f"duration={round(time.time() - start, 2)}s"
    )
    return binned_df


@task(name="Feature Encoding", retries=1, retry_delay_seconds=5)
def encoding_task(binned_df):
    start = time.time()
    log_message("Task 11/13: Feature Encoding started")
    encode_features(binned_df)
    log_message(
        f"Feature Encoding completed | output=data/processed/eda_encoded_data.csv | "
        f"duration={round(time.time() - start, 2)}s"
    )


@task(name="Mutual Information Feature Importance", retries=1, retry_delay_seconds=5)
def mutual_info_task(df):
    start = time.time()
    log_message("Task 12/13: Mutual Information Feature Importance started")
    mi_df = calculate_mutual_information(df)
    log_message(
        f"Mutual Information completed | top_feature={mi_df.iloc[0]['Feature']} | "
        f"duration={round(time.time() - start, 2)}s"
    )
    return mi_df


@task(name="Tree Feature Importance (DT & RF)", retries=1, retry_delay_seconds=5)
def tree_importance_task(df):
    start = time.time()
    log_message("Task 13/13: Decision Tree & Random Forest Feature Importance started")
    tree_res = calculate_tree_feature_importance(df)
    log_message(
        f"Tree Feature Importance completed | DT_acc={tree_res['decision_tree_accuracy']} | "
        f"RF_acc={tree_res['random_forest_accuracy']} | duration={round(time.time() - start, 2)}s"
    )
    return tree_res


@flow(name="Customer Churn DataOps Pipeline", log_prints=True)
def customer_churn_dataops():
    pipeline_start = time.time()
    log_message("========== CUSTOMER CHURN DATAOPS PIPELINE STARTED ==========")

    ingestion_task()
    raw_profiling_task()
    cleaning_task()
    normalization_task()
    quality_report = validation_task()

    ensure_output_dirs()
    eda_df = prepare_dataframe(load_cleaned_data())

    univariate_charts = univariate_task(eda_df)
    bivariate_charts = bivariate_task(eda_df)
    correlation_task(eda_df)
    chi_square_results = chi_square_task(eda_df)
    binned_df = binning_task(eda_df)
    encoding_task(binned_df)
    mi_importance = mutual_info_task(eda_df)
    tree_importance = tree_importance_task(eda_df)

    churn_counts = eda_df["Churn"].value_counts(dropna=False).to_dict()
    eda_summary = {
        "records": int(eda_df.shape[0]),
        "columns": int(eda_df.shape[1]),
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
        json.dump(eda_summary, f, indent=4)

    total_duration = round(time.time() - pipeline_start, 2)
    sig_chi = sum(1 for r in chi_square_results if r["significant"])

    markdown_summary = f"""# Customer Churn DataOps Pipeline Summary (Group 27)

| Metric | Value |
| :--- | :--- |
| **Records Processed** | {eda_summary['records']} |
| **Data Quality Status** | {quality_report.get('quality_status', 'UNKNOWN')} |
| **Univariate Charts** | {eda_summary['univariate_chart_count']} |
| **Bivariate Charts** | {eda_summary['bivariate_chart_count']} |
| **Chi-Square Significant Features** | {sig_chi}/{len(chi_square_results)} (alpha=0.05) |
| **Decision Tree Accuracy** | {tree_importance['decision_tree_accuracy']} |
| **Random Forest Accuracy** | {tree_importance['random_forest_accuracy']} |
| **Total Pipeline Duration** | {total_duration}s |

### Key Output Artifacts
- **Cleaned Dataset:** `data/processed/cleaned_data.csv`
- **Normalized Dataset:** `data/processed/normalized_data.csv`
- **Binned Dataset:** `data/processed/eda_binned_data.csv`
- **Encoded Dataset:** `data/processed/eda_encoded_data.csv`
- **Quality Report:** `outputs/reports/data_quality_report.json`
- **EDA Summary:** `outputs/reports/eda_summary.json`
- **Chi-Square Report:** `outputs/reports/chi_square_report.json`
- **Tree Feature Importance:** `outputs/reports/tree_feature_importance.json`
"""

    artifact_id = create_markdown_artifact(
        key="customer-churn-dataops-summary",
        markdown=markdown_summary,
        description="Automated DataOps summary for Customer Churn Analysis (Group 27)",
    )
    log_message(f"Prefect Cloud artifact published | id={artifact_id}")
    log_message(
        f"========== PIPELINE COMPLETED SUCCESSFULLY ({total_duration}s) =========="
    )
    return {
        "quality_report": quality_report,
        "eda_summary": eda_summary,
        "duration_seconds": total_duration,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Customer Churn DataOps Pipeline Runner"
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run the pipeline a single time immediately instead of serving on a schedule.",
    )
    args = parser.parse_args()

    if args.once:
        customer_churn_dataops()
    else:
        print("Starting Customer Churn DataOps Scheduler (runs every 120 seconds)...")
        customer_churn_dataops.serve(
            name="customer-churn-group27-deployment",
            interval=120,
            limit=1,
            pause_on_shutdown=True,
            tags=["group27", "dataops", "customer-churn"],
            description="Scheduled every 2 minutes for AIMLCZG549 Assignment 1",
        )