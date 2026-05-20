import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.stats.proportion import proportions_ztest
from scipy.stats import chi2_contingency, ttest_ind


# Load dataset
df = pd.read_csv("ab_test_data.csv")

print("\nDataset Preview")
print(df.head())

print("\nDataset Info")
print(df.info())


# Conversion summary
summary = df.groupby("group")["converted"].agg(
    ["sum", "count"]
)

summary["conversion_rate"] = (
    summary["sum"] / summary["count"]
)

print("\nConversion Summary")
print(summary)


# Z-test
conv_control = summary.loc["control", "sum"]
conv_treatment = summary.loc["treatment", "sum"]

n_control = summary.loc["control", "count"]
n_treatment = summary.loc["treatment", "count"]

z_score, p_value = proportions_ztest(
    [conv_treatment, conv_control],
    [n_treatment, n_control],
    alternative="larger"
)

print(f"\nZ-score: {z_score:.2f}")
print(f"P-value: {p_value:.4f}")


# Visualization
plt.figure(figsize=(7, 5))

plt.bar(
    ["Control", "Treatment"],
    [
        summary.loc["control", "conversion_rate"],
        summary.loc["treatment", "conversion_rate"]
    ]
)

plt.ylabel("Conversion Rate")

plt.title("A/B Test Conversion Comparison")

plt.savefig("conversion_comparison.png")

print("\nSaved conversion_comparison.png")


# Chi-square test
contingency_table = pd.crosstab(
    df["device"],
    df["converted"]
)

chi2, chi_p, dof, expected = chi2_contingency(
    contingency_table
)

print(f"\nChi-square P-value: {chi_p:.4f}")


# T-test
control_duration = df[
    df["group"] == "control"
]["session_duration"]

treatment_duration = df[
    df["group"] == "treatment"
]["session_duration"]

t_stat, t_p = ttest_ind(
    treatment_duration,
    control_duration
)

print(f"T-test P-value: {t_p:.4f}")


# Interpretation
print("\nInterpretation")

if p_value < 0.05:
    print("Treatment group performed significantly better.")
else:
    print("No significant difference detected.")


print("\nA/B Testing Analysis Completed")