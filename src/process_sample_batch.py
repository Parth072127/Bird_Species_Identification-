
from pathlib import Path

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
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_PATH = METADATA_DIR / "train_metadata.csv"
AUDIO_DIR = RAW_DATA_DIR / "birdclef-2023" / "train_audio"
OUTPUT_DIR = PROCESSED_DATA_DIR / "sample_batch"

NUM_RECORDINGS = 5


def main():
    metadata = pd.read_csv(METADATA_PATH)
    batch = metadata.head(NUM_RECORDINGS)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_segments = 0
    total_files = 0

    print(f"Processing {len(batch)} training recordings...\n")

    for _, row in batch.iterrows():
        species = str(row["primary_label"])
        audio_path = AUDIO_DIR / str(row["filename"])

        print(f"Loading: {row['filename']}")

        waveform, original_sample_rate = load_audio(audio_path)

        segments = preprocess_and_segment(
            waveform,
            original_sample_rate,
        )

        print(f"  Original sample rate: {original_sample_rate} Hz")
        print(f"  Segments generated: {len(segments)}")

        recording_name = Path(str(row["filename"])).stem

        for segment_index, segment in enumerate(segments):
            mel = generate_mel_spectrogram(
                segment,
                sample_rate=SAMPLE_RATE,
            )

            output_path = OUTPUT_DIR / (
                f"{species}_{recording_name}_segment_{segment_index:03d}.npz"
            )

            save_mel_spectrogram(
                mel=mel,
                output_path=output_path,
                species=species,
                sample_rate=SAMPLE_RATE,
                segment_duration=SEGMENT_DURATION,
            )

            total_segments += 1
            total_files += 1

        print()

    print("BATCH PROCESSING COMPLETED")
    print(f"Original recordings processed: {len(batch)}")
    print(f"Segments generated: {total_segments}")
    print(f"NPZ files saved: {total_files}")
    print(f"Output directory: {OUTPUT_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
