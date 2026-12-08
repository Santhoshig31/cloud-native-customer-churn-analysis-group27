import pandas as pd
import pytest

from src.eda import (
    binning,
    bivariate,
    correlation,
    encoding,
    feature_importance,
    run_eda,
    univariate,
    utils,
)
from src.eda.binning import add_tenure_groups
from src.eda.correlation import cramers_v
from src.eda.encoding import encode_features
from src.eda.run_eda import perform_eda


def sample_data():
    """Small deterministic fixture; never use production output folders."""
    return pd.DataFrame({
        "customerID": ["A1", "A2", "A3", "A4", "A5", "A6"],
        "gender": ["Female", "Male", "Female", "Male", "Female", "Male"],
        "SeniorCitizen": [0, 0, 1, 0, 1, 0],
        "Partner": ["Yes", "No", "No", "Yes", "Yes", "No"],
        "tenure": [1, 14, 30, 50, 60, 10],
        "Contract": ["Month-to-month", "One year", "Month-to-month", "Two year", "Two year", "Month-to-month"],
        "MonthlyCharges": [70.0, 80.0, 90.0, 60.0, 65.0, 95.0],
        "TotalCharges": [70.0, 1120.0, 2700.0, 3000.0, 3900.0, 950.0],
        "PaymentMethod": ["Electronic check", "Mailed check", "Electronic check", "Bank transfer", "Credit card", "Electronic check"],
        "Churn": ["Yes", "No", "Yes", "No", "No", "Yes"],
    })


@pytest.fixture
def isolated_eda_outputs(monkeypatch, tmp_path):
    """Redirect every EDA artifact to pytest's temporary directory.

    This prevents tests using six synthetic rows from overwriting the real
    7,043-row project reports, charts, and processed datasets.
    """
    chart_dir = tmp_path / "visualizations"
    report_dir = tmp_path / "reports"
    processed_dir = tmp_path / "processed"

    for module in (utils, binning, univariate, bivariate, correlation, feature_importance):
        monkeypatch.setattr(module, "CHART_DIR", chart_dir, raising=False)
        monkeypatch.setattr(module, "REPORT_DIR", report_dir, raising=False)
    for module in (utils, encoding, run_eda):
        monkeypatch.setattr(module, "PROCESSED_DIR", processed_dir, raising=False)
    monkeypatch.setattr(run_eda, "REPORT_DIR", report_dir)

    return tmp_path


def test_tenure_binning_adds_expected_column(isolated_eda_outputs):
    result = add_tenure_groups(sample_data())
    assert "TenureGroup" in result.columns
    assert result["TenureGroup"].notna().all()
    assert result["TenureGroup"].value_counts().sum() == 6


def test_cramers_v_is_between_zero_and_one():
    value = cramers_v(pd.Series(["A", "A", "B", "B"]), pd.Series(["X", "X", "Y", "Y"]))
    assert 0.0 <= value <= 1.0


def test_encoding_maps_churn_and_drops_customer_id(isolated_eda_outputs):
    result = encode_features(sample_data())
    assert set(result["Churn"].unique()).issubset({0, 1})
    assert "customerID" not in result.columns
    assert len(result) == 6


def test_perform_eda_returns_summary(isolated_eda_outputs):
    source = sample_data()
    original = source.copy(deep=True)

    result = perform_eda(source)

    assert result["records"] == 6
    assert result["churn_counts"] == {"No": 3, "Yes": 3}
    assert result["univariate_chart_count"] == 9
    assert result["bivariate_chart_count"] == 8
    pd.testing.assert_frame_equal(source, original)

    # Verify artifacts were written only inside pytest's temporary directory.
    assert (isolated_eda_outputs / "reports" / "eda_summary.json").exists()
    assert (isolated_eda_outputs / "processed" / "eda_binned_data.csv").exists()
