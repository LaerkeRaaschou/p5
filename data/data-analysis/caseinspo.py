import json
from pathlib import Path
import re

data_dir = Path(__file__).parent

with open(data_dir / "patients.jsonl", encoding="utf-8") as f:
    patients = [json.loads(line) for line in f if line.strip()]

print(json.dumps(patients[0], indent=2, ensure_ascii=False)[:2000])

for p in patients:
    for note in p["notes"]:
        text = note["text"]
        treatment = text.partition("Aktuel behandling:")[2].split("\n\n")[0].strip()
        hba1c = re.findall(r"HbA1c\D*?(\d+(?:,\d+)?)", text)

        print(p["patient_id"], p["diabetes_type"], note["date"], hba1c)
        print(treatment, "\n")
