
from pathlib import Path

import librosa
import numpy as np


def load_audio(audio_path: str | Path) -> tuple[np.ndarray, int]:
    """
    Load a bird audio recording without changing its original sample rate.

    Args:
        audio_path: Path to the audio file.

    Returns:
        Audio waveform as a NumPy array and its original sample rate.
    """
    audio_path = Path(audio_path)

    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    waveform, sample_rate = librosa.load(
        audio_path,
        sr=None,
        mono=True
    )

    if waveform.size == 0:
        raise ValueError(f"Audio file contains no usable audio: {audio_path}")

    if not np.isfinite(waveform).all():
        raise ValueError(f"Audio contains invalid values: {audio_path}")

    return waveform, sample_rate
