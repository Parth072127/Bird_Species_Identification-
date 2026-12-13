
import tensorflow as tf

from src.config import MODEL_DIR
from src.data_loader import build_dataset

# Saved models
BASELINE_MODEL_PATH = MODEL_DIR / "best_model.keras"
FINETUNED_MODEL_PATH = MODEL_DIR / "finetuned_best_model.keras"

# Fine-tuning settings
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 1e-5


def main():
    print("Loading baseline EfficientNetB0 model...")

    model = tf.keras.models.load_model(BASELINE_MODEL_PATH)

    # Find the EfficientNetB0 backbone.
    backbone = None

    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "efficientnet" in layer.name.lower():
            backbone = layer
            break

    if backbone is None:
        raise RuntimeError(
            "EfficientNetB0 backbone not found. Check src/model.py."
        )

    # Unfreeze the backbone, then freeze its earlier layers.
    backbone.trainable = True

    fine_tune_from = max(0, len(backbone.layers) - 30)

    for layer in backbone.layers[:fine_tune_from]:
        layer.trainable = False

    # Keep Batch Normalization layers frozen.
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    print(f"Backbone layers: {len(backbone.layers)}")
    print(f"Fine-tuning from layer: {fine_tune_from}")
    print(
        "Trainable parameters:",
        f"{sum(int(tf.size(v)) for v in model.trainable_variables):,}",
    )

    # Prepare training and validation datasets.
    train_ds, train_count, _ = build_dataset(
        "train", batch_size=BATCH_SIZE
    )
    val_ds, val_count, _ = build_dataset(
        "val", batch_size=BATCH_SIZE
    )

    train_steps = (train_count + BATCH_SIZE - 1) // BATCH_SIZE
    val_steps = (val_count + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"Training segments: {train_count}")
    print(f"Validation segments: {val_count}")
    print(f"Training steps per epoch: {train_steps}")
    print(f"Validation steps per epoch: {val_steps}")

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(FINETUNED_MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            str(MODEL_DIR / "finetuning_history.csv")
        ),
    ]

    print("\nStarting fine-tuning...")

    model.fit(
        train_ds,
        validation_data=val_ds,
        steps_per_epoch=train_steps,
        validation_steps=val_steps,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    print("\nFine-tuning finished.")
    print(f"Best fine-tuned model: {FINETUNED_MODEL_PATH}")


if __name__ == "__main__":
    main()
