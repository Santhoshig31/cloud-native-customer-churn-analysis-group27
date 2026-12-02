import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from .utils import CHART_DIR, ensure_output_dirs

def run_bivariate_analysis(df):
    ensure_output_dirs()
    sns.set_theme(style="whitegrid")
    generated = []

    categorical_pairs = [
        ("Contract", "Churn"),
        ("PaymentMethod", "Churn"),
        ("InternetService", "Churn"),
        ("gender", "Churn"),
        ("SeniorCitizen", "Churn"),
        ("Partner", "Churn"),
        ("Dependents", "Churn"),
    ]
    for x, y in categorical_pairs:
        if x not in df.columns or y not in df.columns:
            continue
        plt.figure(figsize=(9, 5))
        sns.countplot(data=df, x=x, hue=y)
        plt.title(f"{x} vs {y}")
        plt.xlabel(x)
        plt.ylabel("Number of customers")
        plt.xticks(rotation=25, ha="right")
        plt.legend(title=y)
        plt.tight_layout()
        path = CHART_DIR / f"bivariate_{x.lower()}_vs_churn.png"
        plt.savefig(path, dpi=150)
        plt.close()
        generated.append(str(path))

    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        if col not in df.columns or "Churn" not in df.columns:
            continue
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x="Churn", y=col, color=sns.color_palette()[0])
        plt.title(f"{col} by Churn status")
        plt.xlabel("Churn")
        plt.ylabel(col)
        plt.tight_layout()
        path = CHART_DIR / f"bivariate_{col.lower()}_by_churn.png"
        plt.savefig(path, dpi=150)
        plt.close()
        generated.append(str(path))
    return generated
