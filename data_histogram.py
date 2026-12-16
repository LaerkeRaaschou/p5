"""Explore which dates are used in patient journal entries.

Loops over all patients in data/patients.json (JSON Lines: one patient per line,
or a plain JSON list), skips the IDs listed in the test-split file, extracts the
date of every journal entry, and plots counts per year, per month and per day
of month. Also saves a plot of the most frequent exact dates.

Usage:
    python date_histograms.py
    python date_histograms.py --patients data/patients.json \
        --exclude 8_patient_error_test_set_split.txt --out plots \
        --note-types annual_review nurse
"""

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt


def load_patients(path):
    """Read patients from a JSON Lines file or a JSON list."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_excluded_ids(path):
    if path is None:
        return set()
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip()}


def extract_dates(patients, excluded_ids, note_types=None):
    dates = []
    skipped = 0
    for patient in patients:
        if patient.get("patient_id") in excluded_ids:
            skipped += 1
            continue
        for entry in patient.get("journal", []):
            if note_types and entry.get("note_type") not in note_types:
                continue
            raw = entry.get("date")
            if not raw:
                continue
            try:
                dates.append(date.fromisoformat(raw[:10]))
            except ValueError:
                print(f"Skipping unparseable date {raw!r} for {patient.get('patient_id')}")
    return dates, skipped


def bar_plot(counter, keys, labels, title, xlabel, out_file):
    counts = [counter.get(k, 0) for k in keys]
    fig, ax = plt.subplots(figsize=(max(6, len(keys) * 0.35), 4))
    ax.bar(range(len(keys)), counts, color="#4C72B0")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(labels, rotation=90 if len(keys) > 15 else 0)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of journal entries")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    print(f"Saved {out_file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--patients", default="/Users/laerkeraaschou/Documents/semester5/projekt/new_data/patients.jsonl")
    parser.add_argument("--exclude", default="/Users/laerkeraaschou/Downloads/8_patient_error_test_set_split.txt",
                        help="Text file with one patient ID per line to skip")
    parser.add_argument("--out", default="plots", help="Folder for the PNG files")
    parser.add_argument("--note-types", nargs="*", default=None,
                        help="Only count these note types (e.g. annual_review). Default: all")
    parser.add_argument("--top", type=int, default=30, help="How many exact dates to show")
    args = parser.parse_args()

    patients = load_patients(args.patients)
    excluded = load_excluded_ids(args.exclude)
    dates, skipped = extract_dates(patients, excluded, args.note_types)

    print(f"Patients in file: {len(patients)}, skipped (test split): {skipped}, "
          f"used: {len(patients) - skipped}")
    print(f"Journal dates extracted: {len(dates)}")
    if not dates:
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Per year
    years = Counter(d.year for d in dates)
    year_keys = list(range(min(years), max(years) + 1))
    bar_plot(years, year_keys, [str(y) for y in year_keys],
             "Journal entries per year", "Year", out / "per_year.png")

    # Per month of year
    months = Counter(d.month for d in dates)
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    bar_plot(months, list(range(1, 13)), month_names,
             "Journal entries per month (all years)", "Month", out / "per_month.png")

    # Per day of month
    days = Counter(d.day for d in dates)
    bar_plot(days, list(range(1, 32)), [str(d) for d in range(1, 32)],
             "Journal entries per day of month", "Day of month", out / "per_day_of_month.png")

    # Most frequent exact dates
    exact = Counter(dates)
    top = exact.most_common(args.top)
    top_keys = [d for d, _ in top]
    bar_plot(exact, top_keys, [d.isoformat() for d in top_keys],
             f"Top {len(top)} most used exact dates", "Date", out / "top_exact_dates.png")

    print("\nTop exact dates:")
    for d, n in top[:10]:
        print(f"  {d.isoformat()}  {n}")
    print("\nTop days of month:", days.most_common(5))


if __name__ == "__main__":
    main()
