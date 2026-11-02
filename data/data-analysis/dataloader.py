import json
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

data_dir = Path(__file__).parent  

class CSVDataset(Dataset):
    """One item per row, returned as a dict."""
    def __init__(self, path):
        self.rows = pd.read_csv(path).to_dict("records")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


class JSONLDataset(Dataset):
    """One item per line, returned as a dict."""
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            self.items = [json.loads(line) for line in f if line.strip()]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def keep_as_list(batch):
    return batch  # no stacking — rows and journals stay as dicts


# CSV files
overview = CSVDataset(data_dir / "cohort_overview.csv")
plan     = CSVDataset(data_dir / "cohort_plan_120.csv")
anchors  = CSVDataset(data_dir / "prediction_anchors.csv")

# JSONL files
patients        = JSONLDataset(data_dir / "patients.jsonl")
longitudinal_gt = JSONLDataset(data_dir / "longitudinal_ground_truth.jsonl")
prediction_gt   = JSONLDataset(data_dir / "prediction_ground_truth.jsonl")

print(f"Patients: {len(patients)} | Overview rows: {len(overview)} | Anchors: {len(anchors)}")

# DataLoaders
patient_loader = DataLoader(patients, shuffle=True, collate_fn=keep_as_list)
anchor_loader  = DataLoader(anchors, shuffle=True, collate_fn=keep_as_list)

for batch in patient_loader:
    for patient in batch:
        print(patient["patient_id"], len(patient["journal"]))
    break