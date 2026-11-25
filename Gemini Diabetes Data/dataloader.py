import csv
import json
import re
from pathlib import Path
import pandas as pd
from torch.utils.data import Dataset, DataLoader

data_dir = Path(__file__).parent


def load_cohort_overview_df(path: Path, save_cleaned: bool = True) -> pd.DataFrame:
    """Safely load cohort_overview.csv, repairing unquoted commas inside parentheses
    and stripping repeated batch header rows. Overwrites the CSV cleanly on disk
    when repairs are needed if save_cleaned=True."""
    with open(path, "r", encoding="utf-8") as f:
        raw_lines = [line.strip() for line in f if line.strip()]

    header = next(csv.reader([raw_lines[0]]))
    expected_cols = len(header)
    rows = []
    modified = False

    for line in raw_lines[1:]:
        parsed = next(csv.reader([line]))
        if parsed[0] == "patient_id":
            modified = True
            continue  # Skip repeated header rows from batch generation
        if len(parsed) != expected_cols:
            fixed_line = re.sub(
                r"\(([^)]*)\)",
                lambda m: "(" + m.group(1).replace(",", "<COMMA>") + ")",
                line,
            )
            parsed = [col.replace("<COMMA>", ",") for col in next(csv.reader([fixed_line]))]
            modified = True
        rows.append(parsed)

    df = pd.DataFrame(rows, columns=header)
    numeric_cols = [
        "age_at_first_record",
        "diabetes_duration_at_first_record_years",
        "years_of_followup",
        "baseline_hba1c",
        "final_hba1c",
        "baseline_bmi",
        "final_bmi",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if save_cleaned and modified:
        df.to_csv(path, index=False, encoding="utf-8")
        print(f"[dataloader] Saved cleaned 120-row '{path.name}' to disk.")

    return df


def normalize_patient_record(p: dict) -> dict:
    """Ensure compatibility between the new schema (top-level profile, 'notes', list 'labs',
    'text', 'vitals', 'is_annual_review') and legacy code ('patient_profile', 'journal',
    dict 'labs_dict', 'journal_text')."""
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


class CSVDataset(Dataset):
    """One item per row, returned as a dict."""
    def __init__(self, path: Path, is_cohort_overview: bool = False):
        if is_cohort_overview:
            df = load_cohort_overview_df(path)
        else:
            df = pd.read_csv(path)
        self.rows = df.to_dict("records")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


class JSONLDataset(Dataset):
    """One item per line, returned as a dict."""
    def __init__(self, path: Path, normalize_patient: bool = False):
        with open(path, encoding="utf-8") as f:
            items = [json.loads(line) for line in f if line.strip()]
        if normalize_patient:
            items = [normalize_patient_record(item) for item in items]
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def keep_as_list(batch):
    return batch  # no stacking — rows and patient records stay as dicts


def resolve_path(primary_name: str, fallback_name: str = None) -> Path:
    primary = data_dir / primary_name
    if primary.exists():
        return primary
    if fallback_name and (data_dir / fallback_name).exists():
        print(f"[dataloader] '{primary_name}' not found; using fallback '{fallback_name}'.")
        return data_dir / fallback_name
    return primary


if __name__ == "__main__":
    # Core CSV file
    overview = CSVDataset(data_dir / "cohort_overview.csv", is_cohort_overview=True)

    # Core JSONL files (with automatic fallback to the 2-patient example files if full files aren't placed here yet)
    patients_path = resolve_path("patients.jsonl", "examples_T1D_T2D_patients.jsonl")
    gt_path = resolve_path("longitudinal_ground_truth.jsonl", "examples_T1D_T2D_longitudinal_ground_truth.jsonl")

    patients = JSONLDataset(patients_path, normalize_patient=True)
    longitudinal_gt = JSONLDataset(gt_path)

    # Optional files (only loaded if present on disk)
    plan = CSVDataset(data_dir / "cohort_plan_120.csv") if (data_dir / "cohort_plan_120.csv").exists() else None
    anchors = CSVDataset(data_dir / "prediction_anchors.csv") if (data_dir / "prediction_anchors.csv").exists() else None
    prediction_gt = (
        JSONLDataset(data_dir / "prediction_ground_truth.jsonl")
        if (data_dir / "prediction_ground_truth.jsonl").exists()
        else None
    )

    print(
        f"Patients: {len(patients)} | Overview rows: {len(overview)} | "
        f"Longitudinal GT: {len(longitudinal_gt)} | "
        f"Anchors: {len(anchors) if anchors is not None else 'N/A (not generated)'}"
    )

    # DataLoaders
    patient_loader = DataLoader(patients, batch_size=4, shuffle=False, collate_fn=keep_as_list)
    gt_loader = DataLoader(longitudinal_gt, batch_size=4, shuffle=False, collate_fn=keep_as_list)

    for batch in patient_loader:
        for patient in batch:
            annual_count = sum(1 for n in patient["notes"] if n["is_annual_review"])
            print(
                f"{patient['patient_id']} ({patient['diabetes_type']}, {patient['sex']}): "
                f"{len(patient['notes'])} total notes ({annual_count} annual reviews)"
            )
        break