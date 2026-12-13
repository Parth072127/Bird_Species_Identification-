import random
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import IMAGE_SIZE, N_MELS, SEGMENT_DURATION
from src.mel_spectrogram import load_mel_spectrogram

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

BATCH_SIZE = 16
AUTOTUNE = tf.data.AUTOTUNE


def load_class_mapping():
    """Load the fixed bird species-to-index mapping."""
    path = METADATA_DIR / "class_mapping.json"

    with path.open("r", encoding="utf-8") as file:
        mapping = json.load(file)

    if mapping["num_classes"] != 20:
        raise ValueError("Expected exactly 20 bird species.")

    return mapping


def find_npz_files(split):
    """Find all processed spectrogram files for a split."""
    folder = PROCESSED_DIR / split

    if not folder.is_dir():
        raise FileNotFoundError(f"Split folder not found: {folder}")

    files = sorted(folder.glob("*.npz"))

    if not files:
        raise ValueError(f"No NPZ files found in {folder}")

    return files


def load_one_npz(path, class_to_index):
    """Load one spectrogram and return its image and numeric label."""
    data = load_mel_spectrogram(path)

    mel = data["mel_spectrogram"]
    species = data["species"]

    if mel.shape != (N_MELS, 501):
        raise ValueError(
            f"Unexpected spectrogram shape {mel.shape}: {path}"
        )

    if species not in class_to_index:
        raise ValueError(f"Unknown species '{species}' in {path}")

    if data["segment_duration"] != SEGMENT_DURATION:
        raise ValueError(f"Unexpected segment duration: {path}")

    # Convert log-Mel values to a stable 0-255 image range.
    mel = np.clip(mel, -80.0, 0.0)
    mel = (mel + 80.0) / 80.0 * 255.0
    mel = mel.astype(np.float32)

    # Shape: (128, 501, 1)
    mel = mel[..., np.newaxis]

    # EfficientNetB0 expects three channels.
    mel = np.repeat(mel, 3, axis=-1)

    # Resize to the model's expected input dimensions.
    image = tf.image.resize(
        mel,
        IMAGE_SIZE,
        method="bilinear",
    ).numpy()

    label = np.int32(class_to_index[species])

    return image.astype(np.float32), label


def build_dataset(split, batch_size=BATCH_SIZE):
    """Create a batched TensorFlow dataset from NPZ files."""
    mapping = load_class_mapping()
    class_to_index = mapping["class_to_index"]
    files = find_npz_files(split)

    paths = [str(path) for path in files]

    if split == "train":
        random.Random(42).shuffle(paths)

    # Read each NPZ lazily instead of loading the full dataset into RAM.
    def generator():
        for path in paths:
            image, label = load_one_npz(path, class_to_index)
            yield image, label

    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(
                shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
                dtype=tf.float32,
            ),
            tf.TensorSpec(shape=(), dtype=tf.int32),
        ),
    )

    dataset = dataset.batch(batch_size)
    dataset = dataset.repeat()
    dataset = dataset.prefetch(1)

    return dataset, len(paths), mapping["num_classes"]
