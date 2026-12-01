import pandas as pd
from src.eda.binning import add_tenure_groups
from src.eda.correlation import cramers_v
from src.eda.encoding import encode_features
from src.eda.run_eda import perform_eda

def sample_data():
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
        "Churn": ["Yes", "No", "Yes", "No", "No", "Yes"]
    })

def test_tenure_binning_adds_expected_column():
    result = add_tenure_groups(sample_data())
    assert "TenureGroup" in result.columns
    assert result["TenureGroup"].notna().all()

def test_cramers_v_is_between_zero_and_one():
    value = cramers_v(pd.Series(["A", "A", "B", "B"]), pd.Series(["X", "X", "Y", "Y"]))
    assert 0.0 <= value <= 1.0

def test_encoding_maps_churn_and_drops_customer_id():
    result = encode_features(sample_data())
    assert set(result["Churn"].unique()).issubset({0, 1})
    assert "customerID" not in result.columns

def test_perform_eda_returns_summary():
    result = perform_eda(sample_data())
    assert result["records"] == 6
    assert result["univariate_chart_count"] > 0
    assert result["bivariate_chart_count"] > 0
