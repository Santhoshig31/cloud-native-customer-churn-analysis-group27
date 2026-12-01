from .utils import REPORT_DIR, ensure_output_dirs

def add_tenure_groups(df):
    """Add interpretable tenure bands without changing the source dataframe."""
    ensure_output_dirs()
    data = df.copy()
    if "tenure" not in data.columns:
        raise ValueError("Column 'tenure' is required for tenure binning.")
    bins = [-1, 12, 24, 48, 72]
    labels = ["New (0-12)", "Short-term (13-24)", "Medium-term (25-48)", "Long-term (49-72)"]
    data["TenureGroup"] = __import__("pandas").cut(
        data["tenure"], bins=bins, labels=labels, include_lowest=True
    )
    counts = data["TenureGroup"].value_counts(sort=False, dropna=False)
    counts.rename_axis("TenureGroup").reset_index(name="CustomerCount").to_csv(
        REPORT_DIR / "tenure_group_counts.csv", index=False
    )
    return data
