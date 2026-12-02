
import os
import sys
import time
from pathlib import Path

from prefect import flow, task, get_run_logger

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
        log_message("Data quality report generation failed", "exception")
        raise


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


@flow(
    name="Customer Churn DataOps Pipeline",
    log_prints=True
)
def customer_churn_dataops():

    os.chdir(PROJECT_ROOT)

    pipeline_start = time.time()

    log_message("========== PIPELINE STARTED ==========")

    try:
        # Step 1: Clean raw dataset
        cleaning_task()

        # Step 2: Normalize numerical data
        normalization_task()

        # Step 3: Generate data quality report
        quality_report_task()

        # Step 4: Execute EDA
        eda_task()

        duration = round(time.time() - pipeline_start, 2)

        log_message(
            f"========== PIPELINE COMPLETED SUCCESSFULLY "
            f"Duration: {duration} seconds =========="
        )

    except Exception:
        log_message("========== PIPELINE FAILED ==========", "exception")
        raise


if __name__ == "__main__":

    print("Starting Customer Churn DataOps deployment...")

    # Create a Prefect deployment with a 2-minute schedule.
    # Only one run can execute at a time.
    customer_churn_dataops.serve(
        name="customer-churn-dataops-deployment",
        interval=120,
        limit=1,
        pause_on_shutdown=False,
        tags=["group27", "dataops", "customer-churn"]
    )
