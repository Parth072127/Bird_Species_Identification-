
import numpy as np

from src.data_loader import build_dataset


def main():
    dataset, total_files, num_classes = build_dataset(
        split="train",
        batch_size=4,
    )

    images, labels = next(iter(dataset))

    print("Total training segments:", total_files)
    print("Number of classes:", num_classes)
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Image data type:", images.dtype)
    print("Labels:", labels.numpy().tolist())
    print("All image values finite:", np.isfinite(images.numpy()).all())
    print("Image minimum:", float(images.numpy().min()))
    print("Image maximum:", float(images.numpy().max()))

    assert images.shape == (4, 224, 224, 3)
    assert labels.shape == (4,)
    assert np.isfinite(images.numpy()).all()

    print("\nDATA LOADER TEST PASSED")


if __name__ == "__main__":
    main()
