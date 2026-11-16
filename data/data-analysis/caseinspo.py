import json
from pathlib import Path

data_dir = Path(__file__).parent

with open(data_dir / "patients.jsonl", encoding="utf-8") as f:
    patients = [json.loads(line) for line in f if line.strip()]


first_t2d = next(
    (p for p in patients if p["patient_profile"].get("diabetes_type") == "T2D"),
    None,
)
print(json.dumps(first_t2d, indent=2, ensure_ascii=False))

