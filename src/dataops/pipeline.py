
import os
import sys
import time
from pathlib import Path
from datetime import datetime

from prefect import flow, task, get_run_logger
from prefect.artifacts import create_markdown_artifact

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Make project modules importable
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataops.logging_config import configure_logging


def log_message(message, level="info"):
    """Write messages to Prefect logs and the local log file."""

    prefect_logger = get_run_logger()
    file_logger = configure_logging()

    getattr(prefect_logger, level)(message)
    getattr(file_logger, level)(message)


def discover_generated_files():
    """Find generated reports, charts and processed outputs."""

    search_directories = [
        PROJECT_ROOT / "outputs",
        PROJECT_ROOT / "reports",
        PROJECT_ROOT / "figures",
        PROJECT_ROOT / "charts",
        PROJECT_ROOT / "visualizations",
        PROJECT_ROOT / "data" / "processed",
    ]

    image_extensions = {
        ".png", ".jpg", ".jpeg", ".svg", ".webp"
    }

    report_files = []
    chart_files = []
    other_files = []
    seen = set()

    for directory in search_directories:
        if not directory.exists():
            continue

        for file_path in directory.rglob("*"):
            if not file_path.is_file():
                continue

            # Do not include logs or cache files
            if any(
                part in {
                    "logs", "__pycache__", ".pytest_cache"
                }
                for part in file_path.parts
            ):
                continue

            if file_path.suffix.lower() in {".log", ".pyc"}:
                continue

            relative_path = file_path.relative_to(
                PROJECT_ROOT
            ).as_posix()

            if relative_path in seen:
                continue

            seen.add(relative_path)

            if file_path.suffix.lower() in image_extensions:
                chart_files.append(relative_path)

            elif file_path.suffix.lower() in {
                ".html", ".json", ".pdf", ".xlsx", ".csv",
                ".txt", ".md"
            }:
                report_files.append(relative_path)

            else:
                other_files.append(relative_path)

    return report_files, chart_files, other_files


def publish_pipeline_artifact(
    records_processed,
    cleaned_records,
    univariate_count,
    bivariate_count,
    duration,
):
    """Publish pipeline execution summary to Prefect Cloud."""

    report_files, chart_files, other_files = (
        discover_generated_files()
    )

    def format_files(files):
        if not files:
            return "- No matching generated files found"

        return "\n".join(
            f"- `{file}`" for file in files
        )

    total_charts = univariate_count + bivariate_count

    markdown = f"""
# Customer Churn DataOps Pipeline

**Status:** SUCCESS

**Execution time:** {datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")}

## 1. Data Processing Summary

| Metric | Result |
|---|---:|
| Records after cleaning | {cleaned_records} |
| Records after normalization | {records_processed} |
| Pipeline duration | {duration} seconds |

## 2. EDA Summary

| Visualization | Generated |
|---|---:|
| Univariate charts | {univariate_count} |
| Bivariate charts | {bivariate_count} |
| Total charts | {total_charts} |

## 3. Generated Data Quality Reports

{format_files(report_files)}

## 4. Generated EDA Charts

{format_files(chart_files)}

## 5. Other Generated Files

{format_files(other_files)}

## 6. Pipeline Tasks

- Data Cleaning: Completed
- Data Normalization: Completed
- Data Quality Report: Completed
- Exploratory Data Analysis: Completed

## 7. Output Information

All listed paths are relative to the project root.

The actual files remain in the project output directories.
This artifact provides their names and locations.

**Customer Churn DataOps Pipeline completed successfully.**
"""

    artifact_id = create_markdown_artifact(
        key="customer-churn-dataops-summary",
        markdown=markdown,
        description=(
            "Customer churn pipeline execution summary, "
            "generated reports and EDA chart inventory"
        ),
    )

    log_message(
        f"Prefect artifact published successfully. ID: {artifact_id}"
    )

    return artifact_id


# --------------------------------------------------
# TASK 1: DATA CLEANING
# --------------------------------------------------

@task(name="Data Cleaning")
def cleaning_task():

    start = time.time()

    try:
        from src.preprocessing.clean_data import clean_data

        log_message("Data cleaning started")

        df = clean_data()

        duration = round(time.time() - start, 2)

        log_message(
            f"Data cleaning completed. "
            f"Records: {len(df)}. Duration: {duration} seconds"
        )

        return len(df)

    except Exception:
        log_message("Data cleaning failed", "exception")
        raise


# --------------------------------------------------
# TASK 2: DATA NORMALIZATION
# --------------------------------------------------

@task(name="Data Normalization")
def normalization_task():

    start = time.time()

    try:
        from src.preprocessing.preprocess_data import preprocess_data

        log_message("Data normalization started")

        df = preprocess_data()

        duration = round(time.time() - start, 2)

        log_message(
            f"Data normalization completed. "
            f"Records: {len(df)}. Duration: {duration} seconds"
        )

        return len(df)

    except Exception:
        log_message("Data normalization failed", "exception")
        raise


# --------------------------------------------------
# TASK 3: DATA QUALITY REPORT
# --------------------------------------------------

@task(name="Data Quality Report")
def quality_report_task():

    start = time.time()

    try:
        from src.validation.data_quality_report import (
            generate_quality_report
        )

        log_message("Data quality report generation started")

        report = generate_quality_report()

        duration = round(time.time() - start, 2)

        log_message(
            f"Data quality report generated successfully. "
            f"Duration: {duration} seconds"
        )

        return report

    except Exception:
        log_message(
            "Data quality report generation failed",
            "exception"
        )
        raise


# --------------------------------------------------
# TASK 4: EXPLORATORY DATA ANALYSIS
# --------------------------------------------------

@task(name="Exploratory Data Analysis")
def eda_task():

    start = time.time()

    try:
        from src.eda.utils import load_cleaned_data
        from src.eda.run_eda import perform_eda

        log_message("EDA started")

        cleaned_df = load_cleaned_data()
        summary = perform_eda(cleaned_df)

        duration = round(time.time() - start, 2)

        log_message(
            f"EDA completed successfully. "
            f"Univariate charts: "
            f"{summary['univariate_chart_count']}. "
            f"Bivariate charts: "
            f"{summary['bivariate_chart_count']}. "
            f"Duration: {duration} seconds"
        )

        return summary

    except Exception:
        log_message("EDA failed", "exception")
        raise


# --------------------------------------------------
# MAIN PREFECT FLOW
# --------------------------------------------------

@flow(
    name="Customer Churn DataOps Pipeline",
    log_prints=True
)
def customer_churn_dataops():

    os.chdir(PROJECT_ROOT)

    pipeline_start = time.time()

    log_message("========== PIPELINE STARTED ==========")

    try:

        # Step 1: Data cleaning
        cleaned_records = cleaning_task()

        # Step 2: Data normalization
        normalized_records = normalization_task()

        # Step 3: Data quality report
        quality_report_task()

        # Step 4: EDA
        eda_summary = eda_task()

        duration = round(
            time.time() - pipeline_start, 2
        )

        # Step 5: Publish Prefect Artifact
        try:
            publish_pipeline_artifact(
                records_processed=normalized_records,
                cleaned_records=cleaned_records,
                univariate_count=eda_summary[
                    "univariate_chart_count"
                ],
                bivariate_count=eda_summary[
                    "bivariate_chart_count"
                ],
                duration=duration,
            )

        except Exception:
            log_message(
                "Pipeline completed, but Prefect artifact "
                "publishing failed.",
                "exception"
            )

        log_message(
            f"========== PIPELINE COMPLETED SUCCESSFULLY "
            f"Duration: {duration} seconds =========="
        )

    except Exception:
        log_message(
            "========== PIPELINE FAILED ==========",
            "exception"
        )
        raise


# --------------------------------------------------
# DEPLOYMENT
# --------------------------------------------------

if __name__ == "__main__":

    print("Starting Customer Churn DataOps deployment...")

    customer_churn_dataops.serve(
        name="customer-churn-dataops-deployment",
        interval=120,
        limit=1,
        pause_on_shutdown=False,
        tags=["group27", "dataops", "customer-churn"]
    )
