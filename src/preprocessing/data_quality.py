"""Backward-compatible wrapper around src.validation.data_quality_report."""

from src.validation.data_quality_report import generate_quality_report, run

if __name__ == "__main__":
    run()