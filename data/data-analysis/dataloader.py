import json
import os
from torch.utils.data import Dataset, DataLoader


class PatientDataset(Dataset):
    def __init__(self, data_path):
        self.patients = []

        with open(data_path, 'r', encoding='utf-8') as file:
            for line in file:
                if line.strip():  # Skip empty lines
                    patient = json.loads(line)
                    self.patients.append(patient)

        print(f"Patients loaded: {len(self.patients)}")


    def __len__(self):
        return len(self.patients)

    def __getitem__(self, idx):
        return self.patients[idx]


def main():
    data_path = "data\\data-analysis\\patients.jsonl"
    print("Current working directory:", os.getcwd())
    print("File path:", os.path.abspath(data_path))
    print("File exists:", os.path.exists(data_path))

    dataset = PatientDataset(data_path)
    dataloader = DataLoader(
        dataset, 
        batch_size=1, 
        shuffle=False,
        collate_fn=lambda batch: batch  # Use a simple collate function that returns the batch as is
        )

    print(f"Total number of patients: {len(dataset)}")

    total_entries = 0

    for batch in dataloader:
        patient = batch[0]  
        total_entries += len(patient['journal'])

    print(f"Total number of journal entries across all patients: {total_entries}")

if __name__ == "__main__":
        main()  






