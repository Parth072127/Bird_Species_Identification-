
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

SPLITS = ("train", "val", "test")
EXPECTED_CLASSES = 20


def main():
    species_by_split = {}

    for split in SPLITS:
        path = METADATA_DIR / f"{split}_metadata.csv"
        metadata = pd.read_csv(path)

        if "primary_label" not in metadata.columns:
            raise ValueError(
                f"'primary_label' missing from {path.name}"
            )

        labels = set(metadata["primary_label"].dropna().astype(str))
        species_by_split[split] = labels

        print(
            f"{split}: {len(metadata)} recordings, "
            f"{len(labels)} species"
        )

    train_species = species_by_split["train"]

    if len(train_species) != EXPECTED_CLASSES:
        raise ValueError(
            f"Expected {EXPECTED_CLASSES} training species, "
            f"found {len(train_species)}"
        )

    for split in ("val", "test"):
        if species_by_split[split] != train_species:
            raise ValueError(
                f"Species mismatch between train and {split}"
            )

    class_names = sorted(train_species)

    mapping = {
        "class_names": class_names,
        "class_to_index": {
            name: index
            for index, name in enumerate(class_names)
        },
        "num_classes": len(class_names),
    }

    output_path = METADATA_DIR / "class_mapping.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(mapping, file, indent=4)

    print("\nClass mapping created successfully.")
    print(f"Number of classes: {len(class_names)}")
    print(f"Saved to: {output_path.relative_to(PROJECT_ROOT)}")

    print("\nSpecies-to-index mapping:")
    for name, index in mapping["class_to_index"].items():
        print(f"{index:2d}: {name}")


if __name__ == "__main__":
    main()
