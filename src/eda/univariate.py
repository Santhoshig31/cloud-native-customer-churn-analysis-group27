import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from .utils import CHART_DIR, ensure_output_dirs

def run_univariate_analysis(df):
    ensure_output_dirs()
    sns.set_theme(style="whitegrid")
    generated = []

    categorical = [
        c for c in ["gender", "SeniorCitizen", "Partner", "Dependents",
                    "Contract", "PaymentMethod", "InternetService", "Churn"]
        if c in df.columns
    ]
    for col in categorical:
        plt.figure(figsize=(8, 5))
        order = df[col].astype(str).value_counts().index
        sns.countplot(data=df, x=col, order=order, color=sns.color_palette()[0])
        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Number of customers")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        path = CHART_DIR / f"univariate_{col.lower()}.png"
        plt.savefig(path, dpi=150)
        plt.close()
        generated.append(str(path))

    numeric = [c for c in ["tenure", "MonthlyCharges", "TotalCharges"] if c in df.columns]
    for col in numeric:
        plt.figure(figsize=(8, 5))
        sns.histplot(data=df, x=col, kde=True, bins=30, color=sns.color_palette()[0])
        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Frequency")
        plt.tight_layout()
        path = CHART_DIR / f"univariate_{col.lower()}.png"
        plt.savefig(path, dpi=150)
        plt.close()
        generated.append(str(path))
    return generated
