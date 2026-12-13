
from pathlib import Path
import csv
import logging

import pandas as pd

from src.config import (
    SAMPLE_RATE,
    SEGMENT_DURATION,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    METADATA_DIR,
)
from src.audio_loader import load_audio
from src.audio_preprocessing import preprocess_and_segment
from src.mel_spectrogram import (
    generate_mel_spectrogram,
    save_mel_spectrogram,
    load_mel_spectrogram,
)

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = RAW_DATA_DIR / "birdclef-2023" / "train_audio"

# SAFETY SETTINGS:
# Initially process only 5 training recordings.
# Change to None only after the test passes.
MAX_RECORDINGS_PER_SPLIT = None

SPLITS = {
    "train": METADATA_DIR / "train_metadata.csv",
    "val": METADATA_DIR / "val_metadata.csv",
    "test": METADATA_DIR / "test_metadata.csv",
}

LOG_PATH = PROCESSED_DATA_DIR / "preprocessing_errors.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def is_valid_existing_file(path: Path, species: str) -> bool:
    """Return True only if an existing NPZ file is valid."""
    try:
        data = load_mel_spectrogram(path)

        return (
            data["species"] == species
            and data["sample_rate"] == SAMPLE_RATE
            and data["segment_duration"] == SEGMENT_DURATION
            and data["n_mels"] == 128
            and data["mel_spectrogram"].shape == (128, 501)
        )
    except Exception:
        return False


def record_error(split: str, filename: str, error: str) -> None:
    """Append a processing failure to a CSV log."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not LOG_PATH.exists() or LOG_PATH.stat().st_size == 0

    with LOG_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if write_header:
            writer.writerow(["split", "filename", "error"])

        writer.writerow([split, filename, error])


def process_split(
    split: str,
    metadata_path: Path,
    max_recordings: int | None,
) -> None:
    """Process one recording-level dataset split."""
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}"
        )

    metadata = pd.read_csv(metadata_path)

    required_columns = {"primary_label", "filename"}
    if not required_columns.issubset(metadata.columns):
        raise ValueError(
            f"{metadata_path.name} must contain {required_columns}"
        )

    if metadata["filename"].duplicated().any():
        raise ValueError(
            f"Duplicate filenames found in {metadata_path.name}"
        )

    if max_recordings is not None:
        metadata = metadata.head(max_recordings)

    output_dir = PROCESSED_DATA_DIR / split
    output_dir.mkdir(parents=True, exist_ok=True)

    recordings_processed = 0
    segments_saved = 0
    segments_skipped = 0
    failed_recordings = 0

    logger.info(
        "Starting %s split: %d recordings",
        split,
        len(metadata),
    )

    for _, row in metadata.iterrows():
        relative_audio_path = str(row["filename"])
        species = str(row["primary_label"])
        audio_path = AUDIO_DIR / relative_audio_path

        try:
            waveform, original_sample_rate = load_audio(audio_path)

            segments = preprocess_and_segment(
                waveform,
                original_sample_rate,
            )

            recording_name = Path(relative_audio_path).stem

            for segment_index, segment in enumerate(segments):
                output_path = output_dir / (
                    f"{species}_{recording_name}"
                    f"_segment_{segment_index:03d}.npz"
                )

                # Skip valid files when resuming an interrupted run.
                if is_valid_existing_file(output_path, species):
                    segments_skipped += 1
                    continue

                mel = generate_mel_spectrogram(
                    segment,
                    sample_rate=SAMPLE_RATE,
                )

                save_mel_spectrogram(
                    mel=mel,
                    output_path=output_path,
                    species=species,
                    sample_rate=SAMPLE_RATE,
                    segment_duration=SEGMENT_DURATION,
                )

                # Verify the saved file before counting it.
                if not is_valid_existing_file(output_path, species):
                    raise ValueError(
                        f"Saved file failed validation: {output_path.name}"
                    )

                segments_saved += 1

            recordings_processed += 1

            logger.info(
                "%s | %s | %d segments",
                split,
                relative_audio_path,
                len(segments),
            )

        except Exception as exc:
            failed_recordings += 1
            logger.exception("Failed: %s", relative_audio_path)
            record_error(split, relative_audio_path, str(exc))

    print(f"\n{split.upper()} SPLIT SUMMARY")
    print(f"Recordings completed: {recordings_processed}")
    print(f"New segments saved: {segments_saved}")
    print(f"Existing segments skipped: {segments_skipped}")
    print(f"Failed recordings: {failed_recordings}")
    print(f"Output directory: {output_dir.relative_to(PROJECT_ROOT)}")


def validate_split_metadata() -> None:
    """Check split files and prevent recording-level data leakage."""
    seen_files = {}

    for split, metadata_path in SPLITS.items():
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Missing metadata file: {metadata_path}"
            )

        metadata = pd.read_csv(metadata_path)

        required = {"primary_label", "filename"}
        if not required.issubset(metadata.columns):
            raise ValueError(
                f"Required columns missing in {metadata_path.name}"
            )

        if metadata["filename"].duplicated().any():
            raise ValueError(
                f"Duplicate recordings in {metadata_path.name}"
            )

        for filename in metadata["filename"].astype(str):
            if filename in seen_files:
                raise ValueError(
                    f"Data leakage: {filename} occurs in both "
                    f"{seen_files[filename]} and {split}"
                )
            seen_files[filename] = split

        print(f"{split}: {len(metadata)} original recordings")

    print("Split validation passed: no recording overlap found.")


def main() -> None:
    validate_split_metadata()

    for split, metadata_path in SPLITS.items():
        process_split(
            split=split,
            metadata_path=metadata_path,
            max_recordings=MAX_RECORDINGS_PER_SPLIT,
        )


if __name__ == "__main__":
    main()
