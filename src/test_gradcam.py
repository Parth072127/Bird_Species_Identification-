
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf

from src.config import MODEL_DIR, GRADCAM_DIR, IMAGE_SIZE
from src.data_loader import (
    load_class_mapping,
    find_npz_files,
    load_one_npz,
)
from src.gradcam import generate_gradcam


def main():
    print("Loading class mapping...")

    mapping = load_class_mapping()
    class_to_index = mapping["class_to_index"]

    index_to_class = {
        index: species
        for species, index in class_to_index.items()
    }

    print("Finding a test sample...")

    test_files = find_npz_files("test")
    image, true_label = load_one_npz(
        test_files[0],
        class_to_index,
    )

    print("Loading trained model...")

    model = tf.keras.models.load_model(
        MODEL_DIR / "finetuned_best_model.keras"
    )

    print("Generating Grad-CAM...")

    heatmap, predicted_index, confidence = generate_gradcam(
        model, image
    )

    resized_heatmap = tf.image.resize(
        heatmap[..., tf.newaxis],
        IMAGE_SIZE,
    ).numpy().squeeze()

    GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

    true_species = index_to_class[int(true_label)]
    predicted_species = index_to_class[predicted_index]

    # Save original Mel-spectrogram.
    plt.figure(figsize=(7, 5))
    plt.imshow(image.astype("uint8"))
    plt.title(f"Original Mel-Spectrogram: {true_species}")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(GRADCAM_DIR / "original_mel.png")
    plt.close()

    # Save Grad-CAM heatmap.
    plt.figure(figsize=(7, 5))
    plt.imshow(resized_heatmap, cmap="jet")
    plt.title("Grad-CAM Heatmap")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(GRADCAM_DIR / "gradcam_heatmap.png")
    plt.close()

    # Save overlay of original image and heatmap.
    plt.figure(figsize=(7, 5))
    plt.imshow(image.astype("uint8"))
    plt.imshow(resized_heatmap, cmap="jet", alpha=0.4)
    plt.title("Grad-CAM Overlay")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(GRADCAM_DIR / "gradcam_overlay.png")
    plt.close()

    print("\nGrad-CAM completed successfully!")
    print("Actual species:", true_species)
    print("Predicted species:", predicted_species)
    print(f"Confidence: {confidence * 100:.2f}%")
    print("Saved results to:", GRADCAM_DIR)


if __name__ == "__main__":
    main()
