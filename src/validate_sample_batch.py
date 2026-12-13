
from pathlib import Path

import numpy as np

from src.mel_spectrogram import load_mel_spectrogram


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BATCH_DIR = PROJECT_ROOT / "data" / "processed" / "sample_batch"


def main():
    files = sorted(BATCH_DIR.glob("*.npz"))

    errors = []
    labels = set()
    total_bytes = 0

    print(f"NPZ files found: {len(files)}")

    for file_path in files:
        try:
            data = load_mel_spectrogram(file_path)
            mel = data["mel_spectrogram"]

            if mel.shape != (128, 501):
                errors.append(
                    f"{file_path.name}: unexpected shape {mel.shape}"
                )

            if not np.isfinite(mel).all():
                errors.append(
                    f"{file_path.name}: non-finite values"
                )

            if data["sample_rate"] != 32000:
                errors.append(
                    f"{file_path.name}: incorrect sample rate"
                )

            if data["segment_duration"] != 5:
                errors.append(
                    f"{file_path.name}: incorrect segment duration"
                )

            labels.add(data["species"])
            total_bytes += file_path.stat().st_size

        except Exception as exc:
            errors.append(f"{file_path.name}: {exc}")

    print(f"Species labels: {len(labels)}")
    print(f"Total NPZ size: {total_bytes:,} bytes")
    print(f"All files valid: {len(files) > 0 and not errors}")

    if errors:
        print("\nValidation errors:")
        for error in errors:
            print(f"- {error}")
    else:
        print("All files passed validation.")


if __name__ == "__main__":
    main()
