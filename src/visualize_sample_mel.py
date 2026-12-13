from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

input_path = Path("data/processed/sample/common_bulbul_segment_0.npz")
output_path = Path("outputs/spectrograms/common_bulbul_segment_0.png")

with np.load(input_path) as data:
    mel = data["mel_spectrogram"]
    species = str(data["species"].item())
    sample_rate = int(data["sample_rate"].item())
    duration = int(data["segment_duration"].item())

fig, ax = plt.subplots(figsize=(10, 4))

image = librosa.display.specshow(
    mel,
    sr=sample_rate,
    hop_length=320,
    x_axis="time",
    y_axis="mel",
    cmap="magma",
    ax=ax,
)

ax.set_title(f"Mel-Spectrogram: {species} ({duration}-second segment)")
ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Mel Frequency")
fig.colorbar(image, ax=ax, format="%+2.0f dB", label="Power (dB)")
fig.tight_layout()

output_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print("Visualization created successfully!")
print(f"Output: {output_path}")
print(f"Array shape: {mel.shape}")
print(f"PNG size: {output_path.stat().st_size:,} bytes")
