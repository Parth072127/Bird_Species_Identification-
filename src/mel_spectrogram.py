
from pathlib import Path

import librosa
import numpy as np

from src.config import (
    SAMPLE_RATE,
    SEGMENT_DURATION,
    N_MELS,
    N_FFT,
    HOP_LENGTH,
)


def generate_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """
    Generate a log-Mel-spectrogram from a mono audio segment.

    Returns a 2D float32 NumPy array.
    """
    waveform = np.asarray(waveform, dtype=np.float32)

    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError("Expected a non-empty mono audio waveform.")

    if sample_rate <= 0 or n_mels <= 0 or n_fft <= 0 or hop_length <= 0:
        raise ValueError("Spectrogram parameters must be positive.")

    if not np.isfinite(waveform).all():
        raise ValueError("Waveform contains invalid values.")

    mel_power = librosa.feature.melspectrogram(
        y=waveform,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
    )

    log_mel = librosa.power_to_db(mel_power, ref=np.max)

    return log_mel.astype(np.float32)


def save_mel_spectrogram(
    mel: np.ndarray,
    output_path: str | Path,
    species: str,
    sample_rate: int = SAMPLE_RATE,
    segment_duration: int = SEGMENT_DURATION,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> None:
    """
    Save a Mel-spectrogram and its metadata in a compressed NPZ file.
    """
    mel = np.asarray(mel, dtype=np.float32)
    output_path = Path(output_path)

    if mel.ndim != 2 or mel.size == 0:
        raise ValueError("Mel-spectrogram must be a non-empty 2D array.")

    if not np.isfinite(mel).all():
        raise ValueError("Mel-spectrogram contains invalid values.")

    if not isinstance(species, str) or not species.strip():
        raise ValueError("Species label must be a non-empty string.")

    if sample_rate <= 0 or segment_duration <= 0:
        raise ValueError("Sample rate and duration must be positive.")

    if n_fft <= 0 or hop_length <= 0:
        raise ValueError("FFT size and hop length must be positive.")

    if mel.shape[0] <= 0:
        raise ValueError("Mel-spectrogram must contain Mel bands.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        mel_spectrogram=mel,
        species=np.asarray(species),
        sample_rate=np.asarray(sample_rate, dtype=np.int32),
        segment_duration=np.asarray(segment_duration, dtype=np.int32),
        n_mels=np.asarray(mel.shape[0], dtype=np.int32),
        n_fft=np.asarray(n_fft, dtype=np.int32),
        hop_length=np.asarray(hop_length, dtype=np.int32),
    )


def load_mel_spectrogram(input_path: str | Path) -> dict:
    """
    Load a saved Mel-spectrogram and validate its contents.
    """
    input_path = Path(input_path)

    if not input_path.is_file():
        raise FileNotFoundError(f"NPZ file not found: {input_path}")

    required_keys = {
        "mel_spectrogram",
        "species",
        "sample_rate",
        "segment_duration",
        "n_mels",
        "n_fft",
        "hop_length",
    }

    with np.load(input_path, allow_pickle=False) as data:
        missing = required_keys.difference(data.files)

        if missing:
            raise ValueError(f"Missing NPZ fields: {sorted(missing)}")

        result = {
            key: data[key].copy()
            for key in required_keys
        }

    mel = result["mel_spectrogram"]

    if mel.ndim != 2 or mel.size == 0:
        raise ValueError("Invalid Mel-spectrogram shape.")

    if not np.isfinite(mel).all():
        raise ValueError("Mel-spectrogram contains invalid values.")

    result["species"] = str(result["species"].item())
    result["sample_rate"] = int(result["sample_rate"].item())
    result["segment_duration"] = int(
        result["segment_duration"].item()
    )
    result["n_mels"] = int(result["n_mels"].item())
    result["n_fft"] = int(result["n_fft"].item())
    result["hop_length"] = int(result["hop_length"].item())

    if result["sample_rate"] <= 0 or result["segment_duration"] <= 0:
        raise ValueError("Invalid sample rate or segment duration.")

    if result["n_mels"] != mel.shape[0]:
        raise ValueError("Stored Mel-band count does not match array shape.")

    return result
