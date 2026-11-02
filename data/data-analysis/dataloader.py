import pandas as pd
from pathlib import Path

data_dir = Path(__file__).parent
overview = pd.read_csv(data_dir / "cohort_overview.csv")

features = {
    "age_at_first_record": "Age at first record (years)",
    "diabetes_duration_at_first_record_years": "Diabetes duration at first record (years)",
    "years_of_followup": "Follow-up (years)",
    "baseline_hba1c": "Baseline HbA1c (mmol/mol)",
    "final_hba1c": "Final HbA1c (mmol/mol)",
    "baseline_bmi": r"Baseline BMI (kg/m\textsuperscript{2})",
    "final_bmi": r"Final BMI (kg/m\textsuperscript{2})",
}

stats = overview[list(features)].describe().T
print(stats.round(1))  # check the numbers in the terminal

for col, label in features.items():
    s = stats.loc[col]
    print(f"{label} & {s['mean']:.1f} & {s['std']:.1f} & {s['50%']:.1f} "
          f"& {s['min']:g}--{s['max']:g} \\\\")

    