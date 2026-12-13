
import json
from pathlib import Path

import librosa
import numpy as np
import tensorflow as tf

from src.config import (
    SAMPLE_RATE,
    IMAGE_SIZE,
    MODEL_DIR,
    METADATA_DIR,
    N_MELS,
    N_FFT,
    HOP_LENGTH,
)
from src.audio_loader import load_audio
from src.audio_preprocessing import preprocess_and_segment
from src.mel_spectrogram import generate_mel_spectrogram
from src.gradcam import generate_gradcam


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = MODEL_DIR / "finetuned_best_model.keras"
MAPPING_PATH = METADATA_DIR / "class_mapping.json"

_model = None
_class_names = None


def load_prediction_resources():
    """Load the trained model and bird species mapping."""
    global _model, _class_names

    if _model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

        _model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False,
        )

    if _class_names is None:
        with MAPPING_PATH.open("r", encoding="utf-8") as file:
            mapping = json.load(file)

        _class_names = mapping["class_names"]

        if len(_class_names) != 20:
            raise ValueError("Expected 20 bird species.")

    return _model, _class_names


def prepare_model_image(mel):
    """Apply exactly the same preprocessing used during training."""
    mel = np.clip(mel, -80.0, 0.0)
    mel = (mel + 80.0) / 80.0 * 255.0
    mel = mel.astype(np.float32)

    mel = mel[..., np.newaxis]
    mel = np.repeat(mel, 3, axis=-1)

    image = tf.image.resize(
        mel,
        IMAGE_SIZE,
        method="bilinear",
    ).numpy()

    return image.astype(np.float32)


def predict_audio(audio_path):
    """Predict bird species from an uploaded audio recording."""
    model, class_names = load_prediction_resources()

    waveform, original_sample_rate = load_audio(audio_path)

    segments = preprocess_and_segment(
        waveform,
        original_sample_rate,
    )

    images = []

    for segment in segments:
        mel = generate_mel_spectrogram(
            segment,
            sample_rate=SAMPLE_RATE,
            n_mels=N_MELS,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
        )

        images.append(prepare_model_image(mel))

    batch = np.stack(images).astype(np.float32)

    segment_predictions = model.predict(batch, verbose=0)

    average_probabilities = np.mean(
        segment_predictions,
        axis=0,
    )

    predicted_index = int(np.argmax(average_probabilities))
    confidence = float(average_probabilities[predicted_index])

    # Select the segment with the highest probability
    # for the predicted species to generate Grad-CAM.
    selected_segment_index = int(
        np.argmax(segment_predictions[:, predicted_index])
    )

    heatmap, gradcam_class_index, gradcam_confidence = generate_gradcam(
        model,
        images[selected_segment_index],
    )

    return {
        "predicted_species": class_names[predicted_index],
        "confidence": confidence,
        "segment_count": len(segments),
        "gradcam": {
            "heatmap": heatmap.tolist(),
            "class_index": gradcam_class_index,
            "confidence": gradcam_confidence,
            "segment_index": selected_segment_index,
        },
    }
