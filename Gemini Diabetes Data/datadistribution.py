import csv
import json
import math
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

# Force unbuffered UTF-8 output so PowerShell "| tee" displays lines immediately
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

START_TIME = time.time()


def log_step(msg: str) -> None:
    """Print a timestamped progress message that flushes immediately to the terminal."""
    elapsed = time.time() - START_TIME
    print(f"\n[{elapsed:5.1f}s] >>> {msg}", flush=True)


log_step("Initializing matplotlib (first run on Windows may take 10-20s to build font cache)...")
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so plt never hangs waiting for GUI windows
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
log_step("Matplotlib initialized successfully.")


# ===============================================================
# 1. LOAD & CLEAN DATA (Pure Python — No pandas DLLs required)
# ===============================================================

data_dir = Path(__file__).parent

NUMERIC_OVERVIEW_COLS = [
    "age_at_first_record",
    "diabetes_duration_at_first_record_years",
    "years_of_followup",
    "baseline_hba1c",
    "final_hba1c",
    "baseline_bmi",
    "final_bmi",
]


def load_cohort_overview(path: Path, save_cleaned: bool = True) -> list[dict]:
    """Safely load cohort_overview.csv using Python's built-in csv module,
    repairing unquoted parenthetical commas and removing repeated header rows.
    If save_cleaned=True, overwrites the CSV on disk whenever repairs are made."""
    with open(path, "r", encoding="utf-8") as f:
        raw_lines = [line.strip() for line in f if line.strip()]

    header = next(csv.reader([raw_lines[0]]))
    expected_cols = len(header)
    rows = []
    repaired_rows = []
    removed_headers = 0

    for line_no, line in enumerate(raw_lines[1:], start=2):
        parsed = next(csv.reader([line]))
        if parsed[0] == "patient_id":
            removed_headers += 1
            continue
        if len(parsed) != expected_cols:
            fixed_line = re.sub(
                r"\(([^)]*)\)",
                lambda m: "(" + m.group(1).replace(",", "<COMMA>") + ")",
                line,
            )
            parsed = [col.replace("<COMMA>", ",") for col in next(csv.reader([fixed_line]))]
            repaired_rows.append((line_no, parsed[0]))
        rows.append(parsed)

    if removed_headers or repaired_rows:
        print(
            f"[INFO] Cleaned cohort_overview.csv: removed {removed_headers} repeated header row(s) "
            f"and repaired unquoted commas on {len(repaired_rows)} row(s): {repaired_rows}"
        )

    if save_cleaned and (removed_headers or repaired_rows):
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        print(f"[INFO] Saved cleaned {len(rows)}-row '{path.name}' to disk.")

    records = []
    for r in rows:
        rec = dict(zip(header, r))
        for col in NUMERIC_OVERVIEW_COLS:
            val_str = str(rec.get(col, "")).strip()
            rec[col] = float(val_str) if val_str != "" else None
        records.append(rec)

    return records


def normalize_patient_record(p: dict) -> dict:
    """Normalize a patient record so both new-schema keys ('notes', top-level profile,
    list-based 'labs', 'vitals', 'is_annual_review', 'text') and legacy keys
    ('journal', 'patient_profile', 'labs_dict', 'journal_text') are accessible."""
    profile_keys = [
        "diabetes_type",
        "sex",
        "birth_year",
        "age_at_first_record",
        "diabetes_onset_year",
        "diabetes_duration_at_first_record_years",
        "height_cm",
    ]
    if "patient_profile" not in p:
        p["patient_profile"] = {k: p[k] for k in profile_keys if k in p}
    else:
        for k, v in p["patient_profile"].items():
            p.setdefault(k, v)

    notes = p.get("notes") if "notes" in p else p.get("journal", [])
    p["notes"] = notes
    p["journal"] = notes

    for entry in notes:
        if "text" not in entry and "journal_text" in entry:
            entry["text"] = entry["journal_text"]
        elif "journal_text" not in entry and "text" in entry:
            entry["journal_text"] = entry["text"]

        if "is_annual_review" not in entry:
            entry["is_annual_review"] = (entry.get("note_type") == "annual_review")

        # Distinguish annual reviews (where note_type='physician' and is_annual_review=True)
        entry["effective_note_type"] = (
            "annual_review" if entry.get("is_annual_review") else entry.get("note_type", "unknown")
        )

        raw_labs = entry.get("labs")
        if isinstance(raw_labs, list):
            entry["labs_dict"] = {
                item["code"]: {
                    "name": item.get("name"),
                    "value": item.get("value"),
                    "unit": item.get("unit"),
                    "result_text": item.get("result_text"),
                }
                for item in raw_labs
                if isinstance(item, dict) and "code" in item
            }
        elif isinstance(raw_labs, dict):
            entry["labs_dict"] = raw_labs
        else:
            entry["labs_dict"] = {}

    return p


def resolve_jsonl_path(primary: str, fallback: str) -> Path:
    if (data_dir / primary).exists():
        return data_dir / primary
    print(f"[INFO] '{primary}' not found in {data_dir}; falling back to '{fallback}'.")
    return data_dir / fallback


def compute_stats(values: list[float]) -> tuple[float, float, float, float, float]:
    """Return (mean, sample_std, median, min, max) for a list of numeric values."""
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not clean:
        return (float("nan"),) * 5
    mean_v = statistics.mean(clean)
    std_v = statistics.stdev(clean) if len(clean) > 1 else 0.0
    med_v = statistics.median(clean)
    return mean_v, std_v, med_v, min(clean), max(clean)


log_step("Step 1/8: Loading and cleaning cohort_overview.csv...")
overview = load_cohort_overview(data_dir / "cohort_overview.csv")
overview_by_id = {r["patient_id"]: r for r in overview}
log_step(f"Loaded {len(overview)} patient overview rows.")

log_step("Step 2/8: Loading and normalizing patients.jsonl...")
patients_path = resolve_jsonl_path("patients.jsonl", "examples_T1D_T2D_patients.jsonl")
patients = []
with open(patients_path, encoding="utf-8") as f:
    for idx, line in enumerate(f, start=1):
        if line.strip():
            patients.append(normalize_patient_record(json.loads(line)))
            if idx % 20 == 0:
                print(f"  ... normalized {idx} patients", flush=True)
log_step(f"Loaded and normalized {len(patients)} patients from '{patients_path.name}'.")

log_step("Step 3/8: Loading longitudinal_ground_truth.jsonl...")
gt_path = resolve_jsonl_path("longitudinal_ground_truth.jsonl", "examples_T1D_T2D_longitudinal_ground_truth.jsonl")
with open(gt_path, encoding="utf-8") as f:
    longitudinal_gt = [json.loads(line) for line in f if line.strip()]
log_step(f"Loaded {len(longitudinal_gt)} ground-truth records from '{gt_path.name}'.")


# ===============================================================
# 2. AVAILABLE FEATURES (Report Section 6.1.2)
# ===============================================================

log_step("Step 4/8: Analyzing available features, note types, and lab codes (Section 6.1.2)...")
print("\nPatient profile static fields:")
print(Counter(tuple(p["patient_profile"].keys()) for p in patients))

print("\nJournal / Note entry fields:")
raw_note_keys = [
    k for k in patients[0]["notes"][0].keys()
    if k not in ("journal_text", "effective_note_type", "labs_dict")
]
print(raw_note_keys)
if patients[0]["notes"][0].get("vitals"):
    print("Structured vitals sub-fields:", list(patients[0]["notes"][0]["vitals"].keys()))

raw_note_types = Counter()
effective_note_types = Counter()
lab_types = Counter()
vital_types = Counter()

for patient in patients:
    for entry in patient["notes"]:
        raw_note_types[entry["note_type"]] += 1
        eff_type = entry["effective_note_type"]
        effective_note_types[eff_type] += 1
        if entry["labs_dict"]:
            lab_types[eff_type] += 1
        if entry.get("vitals") and any(v is not None for v in entry["vitals"].values()):
            vital_types[eff_type] += 1

total_notes = sum(effective_note_types.values())
print("\nNote types (effective category, separating annual_review):")
print(f"{'Note type':20} {'Entries':>7} {'%':>7} {'With labs':>10} {'With vitals':>12}")
for note_type, n in effective_note_types.most_common():
    print(
        f"{note_type:20} {n:7d}  {100 * n / total_notes:5.1f} % "
        f"{lab_types[note_type]:10d} {vital_types[note_type]:12d}"
    )
print(f"total: {total_notes}, per patient: {total_notes / len(patients):.1f}")

print("\nRaw note_type field counts:")
for note_type, n in raw_note_types.most_common():
    print(f"{note_type:20} {n:7d}  {100 * n / total_notes:5.1f} %")

shown = set()
for patient in patients:
    for entry in patient["notes"]:
        eff_type = entry["effective_note_type"]
        if eff_type not in shown:
            shown.add(eff_type)
            print(f"\n=== {eff_type} (raw note_type='{entry['note_type']}') ===")
            print(entry["text"])

codes = {}
for patient in patients:
    for entry in patient["notes"]:
        for code, lab in entry["labs_dict"].items():
            codes[code] = (lab["name"], lab["unit"])

print(f"\nLaboratory variables ({len(codes)} total):")
for code, (name, unit) in sorted(codes.items()):
    print(f"{code:10} {str(name):40} {str(unit)}")


# ===============================================================
# 3. DATA DISTRIBUTION & QUALITY CHECK: cohort_overview.csv
# ===============================================================

log_step("Step 5/8: Running quality and distribution checks on cohort_overview.csv (Section 6.1.3)...")
print("\nTrajectories by diabetes type:")
trajectories = sorted({r["overall_trajectory"] for r in overview})
print(f"{'overall_trajectory':20} {'T1D':>6} {'T2D':>6} {'Total':>7}")
for traj in trajectories:
    c_t1d = sum(1 for r in overview if r["overall_trajectory"] == traj and r["diabetes_type"] == "T1D")
    c_t2d = sum(1 for r in overview if r["overall_trajectory"] == traj and r["diabetes_type"] == "T2D")
    print(f"{traj:20} {c_t1d:6d} {c_t2d:6d} {c_t1d + c_t2d:7d}")
tot_t1d = sum(1 for r in overview if r["diabetes_type"] == "T1D")
tot_t2d = sum(1 for r in overview if r["diabetes_type"] == "T2D")
print(f"{'Total':20} {tot_t1d:6d} {tot_t2d:6d} {len(overview):7d}")

print("\nMissing (empty) values in cohort_overview.csv:")
missing_by_col = {}
for col in overview[0].keys():
    m_cnt = sum(1 for r in overview if r[col] is None or str(r[col]).strip() == "")
    if m_cnt > 0:
        missing_by_col[col] = m_cnt
print(missing_by_col if missing_by_col else "0 missing values across all columns")

for col in ["major_comorbidities", "major_complications"]:
    none_count = sum(1 for r in overview if str(r[col]).strip().lower() == "none")
    print(f"Explicit 'None' strings in {col}: {none_count}")

ov_ids = [r["patient_id"] for r in overview]
print("\nDuplicate patient IDs in cohort_overview.csv:", len(ov_ids) - len(set(ov_ids)))

print("\nNumerical ranges in cohort_overview.csv:")
print(f"{'Feature':42} {'Mean':>7} {'SD':>7} {'Median':>7} {'Min':>7} {'Max':>7}")
for col in NUMERIC_OVERVIEW_COLS:
    mean_v, std_v, med_v, min_v, max_v = compute_stats([r[col] for r in overview])
    print(f"{col:42} {mean_v:7.2f} {std_v:7.2f} {med_v:7.2f} {min_v:7.1f} {max_v:7.1f}")

for col in ["diabetes_type", "sex"]:
    print(f"\n{col}:")
    for k, v in Counter(r[col] for r in overview).most_common():
        print(f"  {k}: {v}")


# ===============================================================
# 4. HbA1c TABLE & QUALITY CHECK: patients.jsonl
# ===============================================================

log_step("Step 6/8: Building longitudinal HbA1c table & checking patients.jsonl...")
hba1c_by_patient = defaultdict(list)
for patient in patients:
    pid = patient["patient_id"]
    dtype = patient["patient_profile"]["diabetes_type"]
    traj = overview_by_id.get(pid, {}).get("overall_trajectory", "unknown")
    for entry in patient["notes"]:
        labs = entry["labs_dict"]
        if "NPU27300" in labs and labs["NPU27300"]["value"] is not None:
            dt = datetime.strptime(entry["date"], "%Y-%m-%d")
            hba1c_by_patient[pid].append(
                {
                    "patient_id": pid,
                    "diabetes_type": dtype,
                    "overall_trajectory": traj,
                    "date": dt,
                    "hba1c": float(labs["NPU27300"]["value"]),
                }
            )

for pid, plist in hba1c_by_patient.items():
    plist.sort(key=lambda x: x["date"])
    first_dt = plist[0]["date"]
    for item in plist:
        item["years"] = (item["date"] - first_dt).days / 365.25

print()
ids = [p["patient_id"] for p in patients]
print(
    f"1. Patients: {len(ids)} | duplicates: {len(ids) - len(set(ids))} "
    f"| same IDs as overview: {set(ids) == set(ov_ids)} "
    f"| same order as overview: {ids == ov_ids[:len(ids)]}"
)

unsorted = [
    p["patient_id"]
    for p in patients
    if [e["date"] for e in p["notes"]] != sorted(e["date"] for e in p["notes"])
]
print("2. Journals not in date order:", len(unsorted))

empty = sum(1 for p in patients for e in p["notes"] if not e["text"].strip())
print("3. Empty notes:", empty)

incomplete = sum(
    1
    for p in patients
    for e in p["notes"]
    if e["is_annual_review"] and len(e["labs_dict"]) != 17
)
print("4. Annual reviews without all 17 labs:", incomplete)

base_mismatches = []
final_mismatches = []
for pid in ids:
    if pid in overview_by_id and pid in hba1c_by_patient:
        ov_b = overview_by_id[pid]["baseline_hba1c"]
        ov_f = overview_by_id[pid]["final_hba1c"]
        p_b = hba1c_by_patient[pid][0]["hba1c"]
        p_f = hba1c_by_patient[pid][-1]["hba1c"]
        if ov_b != p_b:
            base_mismatches.append((pid, ov_b, p_b))
        if ov_f != p_f:
            final_mismatches.append((pid, ov_f, p_f))

print(
    f"5. HbA1c baseline mismatches: {len(base_mismatches)} "
    f"| final mismatches: {len(final_mismatches)}"
)
if base_mismatches or final_mismatches:
    print("   Baseline mismatches (pid, overview, journal):", base_mismatches)
    print("   Final mismatches (pid, overview, journal):", final_mismatches)

gt_ids = [g["patient_id"] for g in longitudinal_gt]
traj_mismatches = [
    g["patient_id"]
    for g in longitudinal_gt
    if g["patient_id"] in overview_by_id
    and g.get("overall_trajectory") != overview_by_id[g["patient_id"]]["overall_trajectory"]
]
print(
    f"6. Ground truth records: {len(gt_ids)} | same IDs as patients.jsonl: {gt_ids == ids} "
    f"| trajectory mismatches vs. overview: {len(traj_mismatches)}"
)


# ===============================================================
# 5. INTERNAL CLINICAL, MATHEMATICAL & TEXT CONSISTENCY CHECKS
#    (Appendix A.1 items 10, 13-15 & Appendix A.3 item 33)
# ===============================================================

log_step("Step 7/8: Running internal clinical, mathematical, and text-grounding checks...")

def ckd_epi_2009(scr_umol: float, age: float, sex: str) -> float:
    """Compute eGFR (mL/min/1.73m^2) from serum creatinine (umol/L), age, and sex."""
    scr_mgdl = scr_umol / 88.4
    if str(sex).upper().startswith("F"):
        kappa, alpha, sex_factor = 0.7, -0.329, 1.018
    else:
        kappa, alpha, sex_factor = 0.9, -0.411, 1.0
    ratio = scr_mgdl / kappa
    return 141.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.209) * (0.993 ** age) * sex_factor


def value_appears_in_text(val: float, text: str) -> bool:
    """Check whether a numeric laboratory value appears in the Danish free-text note,
    accounting for decimal commas/dots and 1- or 2-decimal formatting (e.g., 2.3 -> '2,30')."""
    if float(val).is_integer():
        candidates = {str(int(val)), f"{val:.1f}", f"{val:.1f}".replace(".", ",")}
    else:
        s1 = f"{val}"
        s2 = f"{val:.1f}"
        s3 = f"{val:.2f}"
        candidates = {s1, s1.replace(".", ","), s2, s2.replace(".", ","), s3, s3.replace(".", ",")}
    pattern = r"(?<!\d)(?:" + "|".join(re.escape(c) for c in sorted(candidates, key=len, reverse=True)) + r")(?!\d)"
    return bool(re.search(pattern, text))


def validate_internal_consistency(patients_list: list[dict], ov_map: dict) -> dict:
    """Validate internal mathematical, physiological, and text-grounding consistency
    across all loaded patients according to Appendix A.1-A.3 specifications."""
    age_onset_mismatches = []
    bmi_calc_mismatches = []
    bmi_overview_mismatches = []
    ca_corr_mismatches = []
    lipid_friedewald_mismatches = []
    egfr_ckdepi_outliers = []
    electrolyte_outliers = []

    total_annual_reviews = 0
    total_numeric_lab_instances = 0
    numeric_labs_in_text = 0
    missing_lab_in_text_details = []

    annual_word_counts = []
    other_word_counts = []

    for p_idx, p in enumerate(patients_list, start=1):
        if p_idx % 30 == 0:
            print(f"  ... checked internal consistency for {p_idx}/{len(patients_list)} patients", flush=True)
        pid = p["patient_id"]
        prof = p["patient_profile"]
        height_m = float(prof["height_cm"]) / 100.0
        sex = prof["sex"]
        birth_year = prof.get("birth_year")
        onset_year = prof.get("diabetes_onset_year")
        age_first = prof["age_at_first_record"]
        dur_first = prof["diabetes_duration_at_first_record_years"]

        first_note_year = int(p["notes"][0]["date"][:4])
        if birth_year is not None and abs((birth_year + age_first) - first_note_year) > 1:
            age_onset_mismatches.append((pid, "birth_year+age", birth_year + age_first, first_note_year))
        if onset_year is not None and abs((onset_year + dur_first) - first_note_year) > 1:
            age_onset_mismatches.append((pid, "onset_year+duration", onset_year + dur_first, first_note_year))

        patient_annual_bmis = []

        for entry in p["notes"]:
            words = len(entry["text"].split())
            if entry["is_annual_review"]:
                total_annual_reviews += 1
                annual_word_counts.append(words)

                # 1. Vitals: weight_kg & height_cm vs BMI
                vitals = entry.get("vitals") or {}
                w_kg = vitals.get("weight_kg")
                rep_bmi = vitals.get("bmi")
                if w_kg is not None and rep_bmi is not None:
                    calc_bmi = w_kg / (height_m ** 2)
                    patient_annual_bmis.append(float(rep_bmi))
                    if abs(calc_bmi - rep_bmi) > 0.15:
                        bmi_calc_mismatches.append((entry["note_id"], rep_bmi, round(calc_bmi, 2)))

                # 2. Biochemical internal consistency
                labs = entry["labs_dict"]

                # 2a. Albumin-corrected calcium: Ca_corr = Ca + 0.02 * (40 - Albumin)
                if all(k in labs and labs[k]["value"] is not None for k in ("NPU01443", "NPU19673", "NPU04169")):
                    ca = float(labs["NPU01443"]["value"])
                    alb = float(labs["NPU19673"]["value"])
                    ca_corr = float(labs["NPU04169"]["value"])
                    expected_ca_corr = ca + 0.02 * (40.0 - alb)
                    if abs(ca_corr - expected_ca_corr) > 0.05:
                        ca_corr_mismatches.append((entry["note_id"], ca_corr, round(expected_ca_corr, 2)))

                # 2b. Lipid panel (Friedewald): TC = HDL + LDL + TG / 2.2 (for TG < 4.5 mmol/L)
                if all(k in labs and labs[k]["value"] is not None for k in ("NPU01566", "NPU01567", "NPU01568", "NPU04094")):
                    tc = float(labs["NPU01566"]["value"])
                    hdl = float(labs["NPU01567"]["value"])
                    ldl = float(labs["NPU01568"]["value"])
                    tg = float(labs["NPU04094"]["value"])
                    if tg < 4.5:
                        expected_tc = hdl + ldl + (tg / 2.2)
                        if abs(tc - expected_tc) > 0.25:
                            lipid_friedewald_mismatches.append((entry["note_id"], tc, round(expected_tc, 2)))

                # 2c. Creatinine & eGFR plausibility (CKD-EPI 2009)
                if all(k in labs and labs[k]["value"] is not None for k in ("NPU18016", "DNK35302")):
                    scr = float(labs["NPU18016"]["value"])
                    egfr = float(labs["DNK35302"]["value"])
                    note_year = int(entry["date"][:4])
                    curr_age = (note_year - birth_year) if birth_year is not None else (age_first + (note_year - first_note_year))
                    calc_egfr = ckd_epi_2009(scr, curr_age, sex)
                    if abs(egfr - calc_egfr) > 12.0:
                        egfr_ckdepi_outliers.append((entry["note_id"], scr, egfr, round(calc_egfr, 1)))

                # 2d. Sodium & Potassium physiological ranges
                na = labs.get("NPU03429", {}).get("value")
                k_val = labs.get("NPU03230", {}).get("value")
                if na is not None and not (125.0 <= float(na) <= 150.0):
                    electrolyte_outliers.append((entry["note_id"], "P-Natrium", na))
                if k_val is not None and not (2.8 <= float(k_val) <= 6.2):
                    electrolyte_outliers.append((entry["note_id"], "P-Kalium", k_val))

                # 3. Verbatim presence of structured lab values in free-text note
                for code, lab in labs.items():
                    val = lab.get("value")
                    if val is not None:
                        total_numeric_lab_instances += 1
                        if value_appears_in_text(float(val), entry["text"]):
                            numeric_labs_in_text += 1
                        else:
                            missing_lab_in_text_details.append((entry["note_id"], code, val))
            else:
                other_word_counts.append(words)

        # Compare baseline & final BMI against cohort_overview.csv
        if pid in ov_map and patient_annual_bmis:
            ov_base_bmi = float(ov_map[pid]["baseline_bmi"])
            ov_final_bmi = float(ov_map[pid]["final_bmi"])
            if abs(patient_annual_bmis[0] - ov_base_bmi) > 0.15 or abs(patient_annual_bmis[-1] - ov_final_bmi) > 0.15:
                bmi_overview_mismatches.append(
                    (pid, ov_base_bmi, patient_annual_bmis[0], ov_final_bmi, patient_annual_bmis[-1])
                )

    print("\n--- Internal Clinical, Mathematical & Text Consistency Check ---")
    print(f"7. Age & diabetes onset year consistency:        {len(age_onset_mismatches)} mismatches")
    print(f"8. BMI vs. weight_kg/height_m^2 (>0.15 kg/m^2):  {len(bmi_calc_mismatches)} mismatches across {total_annual_reviews} annual reviews")
    print(f"9. Baseline/Final BMI vs. cohort_overview.csv:   {len(bmi_overview_mismatches)} mismatches")
    print(f"10. Albumin-corrected Ca formula (>0.05 mmol/L): {len(ca_corr_mismatches)} mismatches")
    print(f"11. Lipid Friedewald formula (>0.25 mmol/L):     {len(lipid_friedewald_mismatches)} mismatches")
    print(f"12. Creatinine vs. CKD-EPI eGFR (>12 mL/min):    {len(egfr_ckdepi_outliers)} outliers")
    print(f"13. Electrolyte range outliers (Na/K):           {len(electrolyte_outliers)} outliers")
    pct_in_text = (100.0 * numeric_labs_in_text / total_numeric_lab_instances) if total_numeric_lab_instances else 0.0
    print(
        f"14. Structured numeric labs found in note text:  "
        f"{numeric_labs_in_text}/{total_numeric_lab_instances} ({pct_in_text:.1f}%)"
    )
    if missing_lab_in_text_details:
        print(f"    -> Labs not matched verbatim in text: {missing_lab_in_text_details[:10]}")

    ann_m, ann_sd, ann_med, ann_min, ann_max = compute_stats(annual_word_counts)
    print(
        f"15. Annual review word count (mean ± SD, range): "
        f"{ann_m:.0f} ± {ann_sd:.0f} words (median {ann_med:.0f}, range {ann_min:.0f}--{ann_max:.0f})"
    )
    if other_word_counts:
        oth_m, oth_sd, oth_med, oth_min, oth_max = compute_stats(other_word_counts)
        print(
            f"16. Inter-annual note word count (mean ± SD):    "
            f"{oth_m:.0f} ± {oth_sd:.0f} words (median {oth_med:.0f}, range {oth_min:.0f}--{oth_max:.0f})"
        )

    return {
        "age_onset_mismatches": age_onset_mismatches,
        "bmi_calc_mismatches": bmi_calc_mismatches,
        "bmi_overview_mismatches": bmi_overview_mismatches,
        "ca_corr_mismatches": ca_corr_mismatches,
        "lipid_friedewald_mismatches": lipid_friedewald_mismatches,
        "egfr_ckdepi_outliers": egfr_ckdepi_outliers,
        "electrolyte_outliers": electrolyte_outliers,
        "numeric_labs_in_text": (numeric_labs_in_text, total_numeric_lab_instances),
        "annual_word_counts": annual_word_counts,
        "other_word_counts": other_word_counts,
    }


consistency_results = validate_internal_consistency(patients, overview_by_id)


# ===============================================================
# 6. NUMERICAL FEATURES (Table 6.6 LaTeX Rows)
# ===============================================================

log_step("Computing numerical summary features and LaTeX rows (Table 6.6)...")
feature_rows = []
for p in patients:
    pid = p["patient_id"]
    notes = p["notes"]
    dts = [datetime.strptime(e["date"], "%Y-%m-%d") for e in notes]

    # Extract BMI from structured vitals["bmi"] at annual reviews first; fallback to free-text regex
    bmis = []
    for e in notes:
        if e["is_annual_review"]:
            vitals = e.get("vitals") or {}
            if vitals.get("bmi") is not None:
                bmis.append(float(vitals["bmi"]))
            else:
                m = re.search(r"BMI\s*[:=]?\s*(\d+(?:[.,]\d+)?)", e["text"])
                if m:
                    bmis.append(float(m.group(1).replace(",", ".")))

    p_hba1cs = hba1c_by_patient.get(pid, [])
    feature_rows.append(
        {
            "patient_id": pid,
            "age": float(p["patient_profile"]["age_at_first_record"]),
            "duration": float(p["patient_profile"]["diabetes_duration_at_first_record_years"]),
            "followup": (max(dts) - min(dts)).days / 365.25,
            "baseline_hba1c": p_hba1cs[0]["hba1c"] if p_hba1cs else None,
            "final_hba1c": p_hba1cs[-1]["hba1c"] if p_hba1cs else None,
            "baseline_bmi": bmis[0] if bmis else None,
            "final_bmi": bmis[-1] if bmis else None,
        }
    )

table1 = [
    ("age", "Age at first record", "years", 0),
    ("duration", "Diabetes duration at first record", "years", 0),
    ("followup", "Years of follow-up", "years", 1),
    ("baseline_hba1c", "Baseline HbA1c", "mmol/mol", 0),
    ("final_hba1c", "Final HbA1c", "mmol/mol", 0),
    ("baseline_bmi", "Baseline BMI", r"kg/m\textsuperscript{2}", 1),
    ("final_bmi", "Final BMI", r"kg/m\textsuperscript{2}", 1),
]

print(f"\nNumerical features from {patients_path.name} (n = {len(feature_rows)}) [LaTeX rows]:")
for col, label, unit, dec in table1:
    vals = [r[col] for r in feature_rows if r[col] is not None]
    if len(vals) < len(feature_rows):
        print(f"  WARNING: {label} found for only {len(vals)} of {len(feature_rows)} patients")
    mean_v, std_v, med_v, min_v, max_v = compute_stats(vals)
    print(
        f"{label} & {mean_v:.1f} & {std_v:.1f} & {med_v:.1f} "
        f"& {min_v:.{dec}f}--{max_v:.{dec}f} & {unit} \\\\"
    )

overview_col_map = {
    "age": "age_at_first_record",
    "duration": "diabetes_duration_at_first_record_years",
    "followup": "years_of_followup",
    "baseline_hba1c": "baseline_hba1c",
    "final_hba1c": "final_hba1c",
    "baseline_bmi": "baseline_bmi",
    "final_bmi": "final_bmi",
}
print(f"\nNumerical features from cohort_overview.csv (n = {len(overview)}) [LaTeX rows]:")
for col, label, unit, dec in table1:
    ov_col = overview_col_map[col]
    vals = [r[ov_col] for r in overview if r[ov_col] is not None]
    mean_v, std_v, med_v, min_v, max_v = compute_stats(vals)
    print(
        f"{label} & {mean_v:.1f} & {std_v:.1f} & {med_v:.1f} "
        f"& {min_v:.{dec}f}--{max_v:.{dec}f} & {unit} \\\\"
    )


# ===============================================================
# 7. FIGURE: HbA1c over time, improving vs deteriorating
# ===============================================================

log_step("Step 8/8: Generating and saving HbA1c trajectory figures...")
order = ["improving", "deteriorating"]

styles = {
    "T1D": {"color": "Blue", "linestyle": "-", "marker": "o"},
    "T2D": {"color": "Orange", "linestyle": "--", "marker": "s"},
}

fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, sharex=True)
for ax, trajectory in zip(axes, order):
    traj_pids = [
        pid for pid, plist in hba1c_by_patient.items()
        if plist and plist[0]["overall_trajectory"] == trajectory
    ]
    n_t1d = sum(1 for pid in traj_pids if hba1c_by_patient[pid][0]["diabetes_type"] == "T1D")
    n_t2d = sum(1 for pid in traj_pids if hba1c_by_patient[pid][0]["diabetes_type"] == "T2D")

    for pid in traj_pids:
        plist = hba1c_by_patient[pid]
        dtype = plist[0]["diabetes_type"]
        xs = [pt["years"] for pt in plist]
        ys = [pt["hba1c"] for pt in plist]
        ax.plot(xs, ys, markersize=4, linewidth=1, alpha=0.6, **styles[dtype])

    ax.set_title(f"{trajectory.capitalize()} (n = {len(traj_pids)})")
    ax.set_xlabel("Years since first measurement")
    ax.spines[["top", "right"]].set_visible(False)

    counts_by_type = {"T1D": n_t1d, "T2D": n_t2d}
    handles = [
        Line2D([0], [0], markersize=5, **styles[t], label=f"{t} (n = {counts_by_type[t]})")
        for t in ["T1D", "T2D"]
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        loc="upper right" if trajectory == "improving" else "lower right",
    )

axes[0].set_ylabel("HbA1c (mmol/mol)")
plt.tight_layout()
out_fig1 = data_dir / "hba1c_improving_deteriorating.png"
plt.savefig(out_fig1, dpi=300)
plt.close(fig)
print(f"[INFO] Saved figure 1: {out_fig1}", flush=True)


# ===============================================================
# 8. FIGURE: HbA1c over time, the other five trajectory classes
# ===============================================================

other_order = ["stable_good", "stable_suboptimal", "stable_poor", "fluctuating", "complex"]

fig2, axes2 = plt.subplots(1, len(other_order), figsize=(18, 4), sharey=True, sharex=True)
for ax, trajectory in zip(axes2, other_order):
    traj_pids = [
        pid for pid, plist in hba1c_by_patient.items()
        if plist and plist[0]["overall_trajectory"] == trajectory
    ]
    for pid in traj_pids:
        plist = hba1c_by_patient[pid]
        dtype = plist[0]["diabetes_type"]
        xs = [pt["years"] for pt in plist]
        ys = [pt["hba1c"] for pt in plist]
        ax.plot(xs, ys, markersize=4, linewidth=1, alpha=0.6, **styles[dtype])

    ax.set_title(
        f"{trajectory.replace('_', ' ').capitalize()} (n = {len(traj_pids)})"
    )
    ax.set_xlabel("Years since first measurement")
    ax.spines[["top", "right"]].set_visible(False)

handles = [Line2D([0], [0], markersize=5, **styles[t], label=t) for t in ["T1D", "T2D"]]
axes2[0].legend(handles=handles, frameon=False, loc="upper left")

axes2[0].set_ylabel("HbA1c (mmol/mol)")
plt.tight_layout()
out_fig2 = data_dir / "hba1c_other_trajectories.png"
plt.savefig(out_fig2, dpi=300)
plt.close(fig2)
print(f"[INFO] Saved figure 2: {out_fig2}", flush=True)

log_step("All data analysis checks and figures completed successfully!")