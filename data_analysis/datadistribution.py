import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


# Load data
base_dir = Path(__file__).resolve().parent.parent
data_dir = base_dir / "data"
overview = pd.read_csv(data_dir / "cohort_overview.csv")

with open(data_dir / "patients.jsonl", encoding="utf-8") as f:
    patients = [json.loads(line) for line in f if line.strip()]


# ===============================================================
# AVAILABLE FEATURES
# ===============================================================

# Patient profile
print("Patient profile:")
print(Counter(tuple(p["patient_profile"].keys()) for p in patients))

# Journal entry
print("\nJournal entry:")
print(list(patients[0]["journal"][0].keys()))

# Note types
note_types = Counter()
for patient in patients:
    for entry in patient["journal"]:
        note_types[entry["note_type"]] += 1

total = sum(note_types.values())
print("\nNote types:")
for note_type, n in note_types.most_common():
    print(f"{note_type:20} {n:4}  {100 * n / total:5.1f} %")
print(f"total: {total}, per patient: {total / len(patients):.1f}")

# Which note types contain labs
lab_types = Counter()
for patient in patients:
    for entry in patient["journal"]:
        if entry.get("labs"):
            lab_types[entry["note_type"]] += 1
print("\nNote types with labs:", lab_types)

# One example note per note type
shown = set()
for patient in patients:
    for entry in patient["journal"]:
        note_type = entry["note_type"]
        if note_type not in shown:
            shown.add(note_type)
            print(f"\n=== {note_type} ===")
            print(entry["journal_text"])

# Laboratory variables
codes = {}
for patient in patients:
    for entry in patient["journal"]:
        for code, lab in (entry.get("labs") or {}).items():
            codes[code] = (lab["name"], lab["unit"])

print("\nLaboratory variables:")
for code, (name, unit) in sorted(codes.items()):
    print(f"{code:10} {name:40} {unit}")


# ===============================================================
# DATA DISTRIBUTION
# ===============================================================


# Trajectory distribution by diabetes type
print("\nTrajectories by diabetes type:")
print(pd.crosstab(overview["overall_trajectory"], overview["diabetes_type"],
                  margins=True, margins_name="Total"))


# ===============================================================
# QUALITY CHECK: cohort_overview.csv
# ===============================================================

print("\nMissing values:")
print(overview.isna().sum()[lambda s: s > 0])

missing = overview[overview["major_comorbidities"].isna()]
print(missing[["patient_id", "diabetes_type", "overall_trajectory"]])

print("\nDuplicate patient IDs:", overview["patient_id"].duplicated().sum())

print("\nNumerical ranges:")
print(overview.describe().loc[["min", "max"]].T)

for col in ["diabetes_type", "sex"]:
    print(f"\n{col}:")
    print(overview[col].value_counts())


# ===============================================================
# HbA1c TABLE
# ===============================================================

rows = []
for patient in patients:
    for entry in patient["journal"]:
        labs = entry.get("labs") or {}
        if "NPU27300" in labs:  # HbA1c
            rows.append({"patient_id": patient["patient_id"],
                "diabetes_type": patient["patient_profile"]["diabetes_type"],
                "date": entry["date"],
                "hba1c": labs["NPU27300"]["value"]})

hba1c = pd.DataFrame(rows)
hba1c["date"] = pd.to_datetime(hba1c["date"])
hba1c = hba1c.merge(overview[["patient_id", "overall_trajectory"]], on="patient_id")

first = hba1c.groupby("patient_id")["date"].transform("min")
hba1c["years"] = (hba1c["date"] - first).dt.days / 365.25


# ===============================================================
# QUALITY CHECK: patients.jsonl
# ===============================================================

print()
ids = [p["patient_id"] for p in patients]
print("1. Patients:", len(ids), "| duplicates:", len(ids) - len(set(ids)),
      "| same IDs as overview:", set(ids) == set(overview["patient_id"]))

unsorted = [p["patient_id"] for p in patients
            if [e["date"] for e in p["journal"]] != sorted(e["date"] for e in p["journal"])]
print("2. Journals not in date order:", len(unsorted))

empty = sum(1 for p in patients for e in p["journal"] if not e["journal_text"].strip())
print("3. Empty notes:", empty)

incomplete = sum(1 for p in patients for e in p["journal"]
                 if e["note_type"] == "annual_review" and len(e.get("labs") or {}) != 17)
print("4. Annual reviews without all 17 labs:", incomplete)

first_last = hba1c.sort_values("date").groupby("patient_id")["hba1c"].agg(["first", "last"])
cmp = overview.set_index("patient_id")[["baseline_hba1c", "final_hba1c"]].join(first_last)
print("5. Baseline mismatches:", (cmp["baseline_hba1c"] != cmp["first"]).sum(),
      "| final mismatches:", (cmp["final_hba1c"] != cmp["last"]).sum())

# Details of the mismatches
mismatch = cmp[(cmp["baseline_hba1c"] != cmp["first"]) | (cmp["final_hba1c"] != cmp["last"])]
print("\nHbA1c mismatches (overview vs. journal):")
print(mismatch.join(overview.set_index("patient_id")["overall_trajectory"]))


# ===============================================================
# NUMERICAL FEATURES, computed from patients.jsonl
# ===============================================================

feature_rows = []
for p in patients:
    journal = p["journal"]
    dates = pd.to_datetime([e["date"] for e in journal])

    # BMI is only in the free text of the annual reviews, e.g. "BMI 23.2 kg/m²"
    bmis = []
    for e in journal:
        if e["note_type"] == "annual_review":
            m = re.search(r"BMI (\d+(?:[.,]\d+)?) kg", e["journal_text"])
            if m:
                bmis.append(float(m.group(1).replace(",", ".")))

    feature_rows.append({
        "patient_id": p["patient_id"],
        "age": p["patient_profile"]["age_at_first_record"],
        "duration": p["patient_profile"]["diabetes_duration_at_first_record_years"],
        "followup": (dates.max() - dates.min()).days / 365.25,
        "baseline_bmi": bmis[0] if bmis else None,
        "final_bmi": bmis[-1] if bmis else None,
    })

numerical = (pd.DataFrame(feature_rows).set_index("patient_id")
             .join(first_last.rename(columns={"first": "baseline_hba1c",
                                              "last": "final_hba1c"})))

table1 = [
    ("age", "Age at first record", "years", 0),
    ("duration", "Diabetes duration at first record", "years", 0),
    ("followup", "Years of follow-up", "years", 1),
    ("baseline_hba1c", "Baseline HbA1c", "mmol/mol", 0),
    ("final_hba1c", "Final HbA1c", "mmol/mol", 0),
    ("baseline_bmi", "Baseline BMI", r"kg/m\textsuperscript{2}", 1),
    ("final_bmi", "Final BMI", r"kg/m\textsuperscript{2}", 1),
]

print("\nNumerical features from patients.jsonl (LaTeX rows):")
for col, label, unit, dec in table1:
    s = numerical[col]
    if s.count() < len(numerical):
        print(f"  WARNING: {label} found for only {s.count()} of {len(numerical)} patients")
    print(f"{label} & {s.mean():.1f} & {s.std():.1f} & {s.median():.1f} "
          f"& {s.min():.{dec}f}--{s.max():.{dec}f} & {unit} \\\\")


# ===============================================================
# FIGURE: HbA1c over time, improving vs deteriorating
# ===============================================================

order = ["improving", "deteriorating"]

styles = {"T1D": {"color": "Blue", "linestyle": "-", "marker": "o"},   
          "T2D": {"color": "Orange", "linestyle": "--", "marker": "s"}} 

fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, sharex=True)
for ax, trajectory in zip(axes, order):
    group = hba1c[hba1c["overall_trajectory"] == trajectory]
    for (_, dtype), patient_rows in group.groupby(["patient_id", "diabetes_type"]):
        patient_rows = patient_rows.sort_values("date")
        ax.plot(patient_rows["years"], patient_rows["hba1c"],
                markersize=4, linewidth=1, alpha=0.6, **styles[dtype])
    ax.set_title(f"{trajectory.capitalize()} (n = {group['patient_id'].nunique()})")
    ax.set_xlabel("Years since first measurement")
    ax.spines[["top", "right"]].set_visible(False)

    # Legend: one entry per diabetes type
    handles = [Line2D([0], [0], markersize=5, **styles[t],
                      label=f"{t} (n = {group.loc[group['diabetes_type'] == t, 'patient_id'].nunique()})")
               for t in ["T1D", "T2D"]]
    ax.legend(handles=handles, frameon=False,
              loc="upper right" if trajectory == "improving" else "lower right")
    
axes[0].set_ylabel("HbA1c (mmol/mol)")
plt.tight_layout()
plt.savefig(base_dir / "data_analysis" / "hba1c_improving_deteriorating.png", dpi=300)
plt.show()



# ===============================================================
# FIGURE: HbA1c over time, the other five trajectory classes
# ===============================================================

other_order = ["stable_good", "stable_moderate", "persistent_poor", "fluctuating", "complex"]

fig, axes = plt.subplots(1, len(other_order), figsize=(18, 4), sharey=True, sharex=True)
for ax, trajectory in zip(axes, other_order):
    group = hba1c[hba1c["overall_trajectory"] == trajectory]
    for (_, dtype), patient_rows in group.groupby(["patient_id", "diabetes_type"]):
        patient_rows = patient_rows.sort_values("date")
        ax.plot(patient_rows["years"], patient_rows["hba1c"],
                markersize=4, linewidth=1, alpha=0.6, **styles[dtype])
    ax.set_title(f"{trajectory.replace('_', ' ').capitalize()} "
                 f"(n = {group['patient_id'].nunique()})")
    ax.set_xlabel("Years since first measurement")
    ax.spines[["top", "right"]].set_visible(False)

# One shared legend in the first panel
handles = [Line2D([0], [0], markersize=5, **styles[t], label=t) for t in ["T1D", "T2D"]]
axes[0].legend(handles=handles, frameon=False, loc="upper left")

axes[0].set_ylabel("HbA1c (mmol/mol)")
plt.tight_layout()
plt.savefig(base_dir / "data_analysis" / "hba1c_other_trajectories.png", dpi=300)
plt.show()