
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from src.config import MODEL_DIR, PLOTS_DIR
from src.data_loader import find_npz_files, load_class_mapping
from src.mel_spectrogram import load_mel_spectrogram
from src.config import IMAGE_SIZE, N_MELS, SEGMENT_DURATION


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

MODEL_PATH = MODEL_DIR / "finetuned_best_model.keras"

CONFUSION_MATRIX_PATH = PLOTS_DIR / "finetuned_confusion_matrix.png"
REPORT_PATH = REPORT_DIR / "finetuned_classification_report.txt"
METRICS_PATH = REPORT_DIR / "finetuned_test_metrics.json"


def prepare_image(npz_path):
    """Convert a saved Mel-spectrogram into EfficientNetB0 input."""
    data = load_mel_spectrogram(npz_path)

    mel = data["mel_spectrogram"]
    species = data["species"]

    if mel.shape != (N_MELS, 501):
        raise ValueError(
            f"Unexpected spectrogram shape {mel.shape}: {npz_path}"
        )

    if data["segment_duration"] != SEGMENT_DURATION:
        raise ValueError(
            f"Unexpected segment duration: {npz_path}"
        )

    mel = np.clip(mel, -80.0, 0.0)
    mel = ((mel + 80.0) / 80.0) * 255.0
    mel = mel.astype(np.float32)

    # Convert to 3 channels
    mel = mel[..., np.newaxis]
    mel = np.repeat(mel, 3, axis=-1)

    # Resize to model input dimensions
    image = tf.image.resize(mel, IMAGE_SIZE).numpy()

    return image.astype(np.float32), species


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading class mapping...")
    mapping = load_class_mapping()
    class_to_index = mapping["class_to_index"]

    # Convert class indices to names in their correct order
    class_names = [
        species
        for species, index in sorted(
            class_to_index.items(),
            key=lambda item: item[1]
        )
    ]

    print("Loading best saved model...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("Finding test files...")
    test_files = find_npz_files("test")

    y_true = []
    y_pred = []

    print(f"Test segments: {len(test_files)}")

    # Process one segment at a time to limit RAM usage
    for i, path in enumerate(test_files, start=1):
        image, species = prepare_image(path)

        if species not in class_to_index:
            raise ValueError(
                f"Unknown species '{species}' in {path}"
            )

        probabilities = model.predict(
            np.expand_dims(image, axis=0),
            verbose=0
        )

        predicted_index = int(np.argmax(probabilities[0]))
        true_index = class_to_index[species]

        y_true.append(true_index)
        y_pred.append(predicted_index)

        if i % 500 == 0 or i == len(test_files):
            print(f"Evaluated {i}/{len(test_files)} segments")

    # Overall segment-level accuracy
    test_accuracy = accuracy_score(y_true, y_pred)

    print("\n" + "=" * 55)
    print("TEST EVALUATION RESULTS")
    print("=" * 55)
    print(f"Test segments: {len(y_true)}")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")

    # Per-species classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0
    )

    print("\nClassification Report:\n")
    print(report)

    REPORT_PATH.write_text(
        "Segment-level test evaluation\n\n"
        f"Test segments: {len(y_true)}\n"
        f"Test accuracy: {test_accuracy * 100:.2f}%\n\n"
        + report,
        encoding="utf-8"
    )

    # Save numerical metrics
    metrics = {
        "evaluation_level": "segment",
        "test_segments": len(y_true),
        "test_accuracy": float(test_accuracy),
        "model": str(MODEL_PATH),
    }

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    # Generate confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names)))
    )

    fig, ax = plt.subplots(figsize=(16, 13))

    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted Species",
        ylabel="Actual Species",
        title="EfficientNetB0 Fine-Tuned - Test Confusion Matrix"
    )

    plt.setp(ax.get_xticklabels(), rotation=90)
    plt.setp(ax.get_yticklabels(), rotation=0)

    # Display the number of predictions in each cell
    threshold = cm.max() / 2 if cm.size else 0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=8
            )

    fig.tight_layout()

    fig.savefig(
        CONFUSION_MATRIX_PATH,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
