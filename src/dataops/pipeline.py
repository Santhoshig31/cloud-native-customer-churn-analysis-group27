"""
pipeline.py -- Main Prefect 3 DataOps Pipeline (Group 27)
=========================================================
Orchestrates the end-to-end Telco Customer Churn pipeline:
    1. Data Ingestion (load_data)
    2. Raw Data Profiling (explore_data)
    3. Data Cleaning & Imputation (clean_data)
    4. Data Normalization (preprocess_data)
    5. Automated Data Quality Report (data_quality_report)
    6. Exploratory Data Analysis + MI/DT/RF Feature Importance (run_eda)
    7. Prefect Cloud Markdown Artifact Publication

Run once immediately:
    python -m src.dataops.pipeline --once

Serve on a 2-minute schedule (Assignment 1 Sub-Objective 1.5):
    python -m src.dataops.pipeline
"""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from prefect import flow, task, get_run_logger
from prefect.artifacts import create_markdown_artifact

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataops.logging_config import configure_logging
from src.ingestion import load_data as ingestion_mod
from src.ingestion import explore_data as profiling_mod
from src.preprocessing import clean_data as cleaning_mod
from src.preprocessing import preprocess_data as normalization_mod
from src.validation import data_quality_report as quality_mod
from src.eda.utils import load_cleaned_data
from src.eda.run_eda import perform_eda


def log_message(message: str, level: str = "info") -> None:
    """Write structured logs to both Prefect Cloud UI and local log file."""
    prefect_logger = get_run_logger()
    file_logger = configure_logging()
    getattr(prefect_logger, level)(message)
    getattr(file_logger, level)(message)


# ------------------------------------------------------------------
# PREFECT TASKS (Dual-mode wrappers with retries)
# ------------------------------------------------------------------

@task(name="Data Ingestion", retries=2, retry_delay_seconds=5)
def ingestion_task() -> dict:
    start = time.time()
    log_message("Task 1/6: Data Ingestion started")
    result = ingestion_mod.run()
    log_message(
        f"Data Ingestion completed | rows={result['rows']} | cols={result['columns']} "
        f"| duration={round(time.time() - start, 2)}s"
    )
    return result


@task(name="Raw Data Profiling", retries=1, retry_delay_seconds=5)
def profiling_task() -> dict:
    start = time.time()
    log_message("Task 2/6: Raw Data Profiling (summary stats, dtypes, nulls) started")
    result = profiling_mod.run()
    log_message(
        f"Raw Data Profiling completed | missing={result['total_missing_values']} "
        f"| duplicates={result['duplicate_rows']} | duration={round(time.time() - start, 2)}s"
    )
    return result


@task(name="Data Cleaning", retries=1, retry_delay_seconds=5)
def cleaning_task() -> dict:
    start = time.time()
    log_message("Task 3/6: Data Cleaning & Imputation started")
    result = cleaning_mod.run()
    log_message(
        f"Data Cleaning completed | records={result['records']} "
        f"| remaining_nulls={result['missing_values_remaining']} "
        f"| duration={round(time.time() - start, 2)}s"
    )
    return result


@task(name="Data Normalization", retries=1, retry_delay_seconds=5)
def normalization_task() -> dict:
    start = time.time()
    log_message("Task 4/6: Data Normalization (MinMaxScaler) started")
    result = normalization_mod.run()
    log_message(
        f"Data Normalization completed | records={result['records']} "
        f"| duration={round(time.time() - start, 2)}s"
    )
    return result


@task(name="Data Quality Validation", retries=1, retry_delay_seconds=5)
def quality_report_task() -> dict:
    start = time.time()
    log_message("Task 5/6: Data Quality Validation started")
    report = quality_mod.run()
    log_message(
        f"Data Quality Validation completed | status={report['quality_status']} "
        f"| duration={round(time.time() - start, 2)}s"
    )
    return report


@task(name="Exploratory Data Analysis", retries=1, retry_delay_seconds=5)
def eda_task() -> dict:
    start = time.time()
    log_message("Task 6/6: Exploratory Data Analysis started")
    cleaned_df = load_cleaned_data()
    summary = perform_eda(cleaned_df)
    tree = summary.get("tree_feature_importance", {})
    log_message(
        f"EDA completed | univariate={summary['univariate_chart_count']} "
        f"| bivariate={summary['bivariate_chart_count']} "
        f"| DT_acc={tree.get('decision_tree_accuracy')} "
        f"| RF_acc={tree.get('random_forest_accuracy')} "
        f"| duration={round(time.time() - start, 2)}s"
    )
    return summary


def publish_pipeline_artifact(
    ingestion: dict,
    cleaning: dict,
    normalization: dict,
    quality: dict,
    eda: dict,
    duration: float,
):
    """Publish an executive Markdown summary artifact to Prefect Cloud."""
    total_charts = eda["univariate_chart_count"] + eda["bivariate_chart_count"]
    tree = eda.get("tree_feature_importance", {})

    markdown = f"""# Customer Churn DataOps Pipeline — Group 27

**Status:** `{quality['quality_status']}`  
**Execution Time:** {datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")}  
**Total Duration:** {duration} seconds

## Pipeline Metrics

| Stage | Result |
|---|---:|
| Raw Records Ingested | {ingestion['rows']} |
| Records After Cleaning | {cleaning['records']} |
| Remaining Missing Values | {cleaning['missing_values_remaining']} |
| Records Normalized (`[0, 1]`) | {normalization['records']} |
| Data Quality Status | **{quality['quality_status']}** |
| Univariate Charts Generated | {eda['univariate_chart_count']} |
| Bivariate Charts Generated | {eda['bivariate_chart_count']} |
| Total Visualizations | {total_charts} |
| Decision Tree Accuracy | {tree.get('decision_tree_accuracy', 'N/A')} (Top: `{tree.get('decision_tree_top_feature', 'N/A')}`) |
| Random Forest Accuracy | {tree.get('random_forest_accuracy', 'N/A')} (Top: `{tree.get('random_forest_top_feature', 'N/A')}`) |

## Key Output Artifacts
- Cleaned Dataset: `data/processed/cleaned_data.csv`
- Normalized Dataset: `data/processed/normalized_data.csv`
- Quality Report: `outputs/reports/data_quality_report.json`
- EDA Summary: `outputs/reports/eda_summary.json`
- Tree Feature Importance: `outputs/reports/tree_feature_importance.json`
"""
    artifact_id = create_markdown_artifact(
        key="customer-churn-dataops-summary",
        markdown=markdown,
        description="Group 27 Customer Churn DataOps execution summary and quality status",
    )
    log_message(f"Prefect Cloud artifact published | id={artifact_id}")
    return artifact_id


# ------------------------------------------------------------------
# MAIN PREFECT FLOW
# ------------------------------------------------------------------

@flow(name="Customer Churn DataOps Pipeline", log_prints=True)
def customer_churn_dataops() -> dict:
    """End-to-end automated DataOps flow for Telco Customer Churn."""
    os.chdir(PROJECT_ROOT)
    pipeline_start = time.time()
    log_message("========== CUSTOMER CHURN DATAOPS PIPELINE STARTED ==========")

    ingestion = ingestion_task()
    profiling_task()
    cleaning = cleaning_task()
    normalization = normalization_task()
    quality = quality_report_task()
    eda = eda_task()

    duration = round(time.time() - pipeline_start, 2)

    try:
        publish_pipeline_artifact(
            ingestion=ingestion,
            cleaning=cleaning,
            normalization=normalization,
            quality=quality,
            eda=eda,
            duration=duration,
        )
    except Exception:
        log_message("Pipeline succeeded, but artifact publishing failed.", "exception")

    log_message(f"========== PIPELINE COMPLETED SUCCESSFULLY ({duration}s) ==========")
    return {
        "status": quality["quality_status"],
        "duration_seconds": duration,
        "records_processed": normalization["records"],
        "total_charts": eda["univariate_chart_count"] + eda["bivariate_chart_count"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Customer Churn Prefect DataOps Pipeline")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Execute the flow once immediately instead of starting the 2-minute scheduler.",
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
            pause_on_shutdown=False,
            tags=["group27", "dataops", "customer-churn"],
            description="Scheduled every 2 minutes for AIMLCZG549:API Driven Assignment 1",
        )