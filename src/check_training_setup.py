
from pathlib import Path

from src.data_loader import build_dataset
from src.model import build_model

print("Checking dataset and model setup...")

for split in ("train", "val"):
    dataset, count, num_classes = build_dataset(split, batch_size=16)

    print(f"\n{split.upper()} dataset")
    print(f"Number of segments: {count}")
    print(f"Number of classes: {num_classes}")

    images, labels = next(iter(dataset))
    print(f"Image batch shape: {images.shape}")
    print(f"Label batch shape: {labels.shape}")

    assert images.shape[1:] == (224, 224, 3)
    assert labels.shape[0] > 0

print("\nChecking EfficientNetB0 model...")
model = build_model()

assert model.input_shape == (None, 224, 224, 3)
assert model.output_shape == (None, 20)

print("Model input:", model.input_shape)
print("Model output:", model.output_shape)
print("\nTRAINING SETUP CHECK PASSED")
