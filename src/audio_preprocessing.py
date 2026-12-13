
import librosa
import numpy as np

from src.config import SAMPLE_RATE, SEGMENT_DURATION


def resample_audio(
    waveform: np.ndarray,
    original_sample_rate: int,
    target_sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Convert audio to the configured sample rate."""
    waveform = np.asarray(waveform, dtype=np.float32)

    if waveform.size == 0:
        raise ValueError("Waveform is empty.")

    if original_sample_rate <= 0 or target_sample_rate <= 0:
        raise ValueError("Sample rates must be positive.")

    if original_sample_rate == target_sample_rate:
        return waveform

    return librosa.resample(
        waveform,
        orig_sr=original_sample_rate,
        target_sr=target_sample_rate,
    ).astype(np.float32)


def segment_audio(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    segment_duration: int = SEGMENT_DURATION,
) -> np.ndarray:
    """Split audio into fixed-length segments and pad the final segment."""
    waveform = np.asarray(waveform, dtype=np.float32)

    if waveform.size == 0:
        raise ValueError("Waveform is empty.")

    if sample_rate <= 0 or segment_duration <= 0:
        raise ValueError("Sample rate and duration must be positive.")

    samples_per_segment = sample_rate * segment_duration
    number_of_segments = (
        len(waveform) + samples_per_segment - 1
    ) // samples_per_segment

    segments = []

    for index in range(number_of_segments):
        start = index * samples_per_segment
        segment = waveform[start:start + samples_per_segment]

        if len(segment) < samples_per_segment:
            segment = np.pad(
                segment,
                (0, samples_per_segment - len(segment)),
                mode="constant",
            )

        segments.append(segment)

    return np.stack(segments).astype(np.float32)


def preprocess_and_segment(
    waveform: np.ndarray,
    original_sample_rate: int,
) -> np.ndarray:
    """Resample audio and divide it into configured segments."""
    waveform = resample_audio(
        waveform,
        original_sample_rate,
        SAMPLE_RATE,
    )

    return segment_audio(
        waveform,
        SAMPLE_RATE,
        SEGMENT_DURATION,
    )
