
from pathlib import Path
import csv

import numpy as np

from src.mel_spectrogram import load_mel_spectrogram

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ERROR_REPORT = PROCESSED_DIR / "npz_validation_errors.csv"

SPLITS = ("train", "val", "test")
EXPECTED_SHAPE = (128, 501)

total_checked = 0
total_invalid = 0
error_rows = []

for split in SPLITS:
    split_dir = PROCESSED_DIR / split
    files = list(split_dir.glob("*.npz"))

    print(f"\nValidating {split}: {len(files)} files")

    split_checked = 0
    split_invalid = 0

    for index, path in enumerate(files, start=1):
        try:
            data = load_mel_spectrogram(path)
            mel = data["mel_spectrogram"]

            problems = []

            if mel.shape != EXPECTED_SHAPE:
                problems.append(f"Unexpected shape: {mel.shape}")

            if not np.isfinite(mel).all():
                problems.append("Non-finite numerical values")

            if not data["species"].strip():
                problems.append("Missing species label")

            if problems:
                message = "; ".join(problems)
                error_rows.append([split, path.name, message])
                split_invalid += 1
            else:
                split_checked += 1

        except Exception as error:
            error_rows.append([split, path.name, str(error)])
            split_invalid += 1

        if index % 5000 == 0:
            print(f"  Checked {index}/{len(files)} files")

    total_checked += split_checked + split_invalid
    total_invalid += split_invalid

    print(f"Valid files: {split_checked}")
    print(f"Invalid files: {split_invalid}")

if error_rows:
    with ERROR_REPORT.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["split", "filename", "error"])
        writer.writerows(error_rows)

    print(f"\nError report saved to: {ERROR_REPORT}")
else:
    print("\nNo error report needed; all files passed.")

print("\n========== FINAL VALIDATION ==========")
print(f"Total files checked: {total_checked}")
print(f"Invalid files: {total_invalid}")
print(f"Valid files: {total_checked - total_invalid}")

if total_invalid == 0:
    print("RESULT: ALL FILES PASSED VALIDATION")
else:
    print("RESULT: SOME FILES NEED INVESTIGATION")
