import json
import pandas as pd
from scipy.stats import chi2_contingency
from .utils import REPORT_DIR, ensure_output_dirs


def run_chi_square_tests(df: pd.DataFrame, alpha: float = 0.05) -> list[dict]:
    """
    Perform Chi-Square tests of independence between categorical features and Churn.
    """
    ensure_output_dirs()
    if "Churn" not in df.columns:
        return []

    candidate_cols = [
        "Contract",
        "InternetService",
        "PaymentMethod",
        "OnlineSecurity",
        "TechSupport",
        "PaperlessBilling",
        "gender",
    ]
    results = []
    for col in candidate_cols:
        if col not in df.columns:
            continue
        contingency = pd.crosstab(df[col], df["Churn"])
        if contingency.shape[0] < 2 or contingency.shape[1] < 2:
            continue

        chi2, p_val, dof, _ = chi2_contingency(contingency)
        results.append(
            {
                "feature": col,
                "chi2_statistic": round(float(chi2), 4),
                "p_value": round(float(p_val), 6),
                "degrees_of_freedom": int(dof),
                "alpha": alpha,
                "significant": bool(p_val < alpha),
                "conclusion": (
                    "Reject H0 (statistically significant association with Churn)"
                    if p_val < alpha
                    else "Fail to reject H0 (no significant association with Churn)"
                ),
            }
        )

    with open(REPORT_DIR / "chi_square_report.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    return results