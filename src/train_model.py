
import csv
from pathlib import Path

import tensorflow as tf
import matplotlib.pyplot as plt

from src.data_loader import build_dataset
from src.model import build_model
from src.config import MODEL_DIR, PLOTS_DIR


# Training settings
EPOCHS = 40
BATCH_SIZE = 16
RANDOM_SEED = 42

tf.keras.utils.set_random_seed(RANDOM_SEED)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "best_model.keras"
LATEST_MODEL_PATH = MODEL_DIR / "latest_checkpoint.keras"
HISTORY_PATH = MODEL_DIR / "training_history.csv"

ACCURACY_PLOT_PATH = PLOTS_DIR / "training_accuracy.png"
LOSS_PLOT_PATH = PLOTS_DIR / "training_loss.png"


def read_training_history():
    """Read metrics from previously completed epochs."""
    if not HISTORY_PATH.exists():
        return []

    with HISTORY_PATH.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main():
    print("=" * 60)
    print("BIRD SPECIES IDENTIFICATION - EFFICIENTNETB0")
    print("=" * 60)

    # Read previous training history
    previous_history = read_training_history()
    completed_epochs = len(previous_history)

    # Load training data
    print("\nLoading training dataset...")
    train_ds, train_count, num_classes = build_dataset(
        "train", batch_size=BATCH_SIZE
    )

    # Load validation data
    print("Loading validation dataset...")
    val_ds, val_count, _ = build_dataset(
        "val", batch_size=BATCH_SIZE
    )

    steps_per_epoch = (train_count + BATCH_SIZE - 1) // BATCH_SIZE
    validation_steps = (val_count + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"\nTraining segments: {train_count}")
    print(f"Validation segments: {val_count}")
    print(f"Number of classes: {num_classes}")
    print(f"Training steps per epoch: {steps_per_epoch}")
    print(f"Validation steps per epoch: {validation_steps}")

    # Prefer the latest checkpoint on future restarts.
    # For this first continuation, load the existing best model.
    if LATEST_MODEL_PATH.exists():
        print("\nLoading latest training checkpoint...")
        model = tf.keras.models.load_model(LATEST_MODEL_PATH)

    elif BEST_MODEL_PATH.exists():
        print("\nLoading your saved best model...")
        model = tf.keras.models.load_model(BEST_MODEL_PATH)

    else:
        print("\nNo saved model found. Building a new model...")
        model = build_model(num_classes=num_classes)

    print(f"Starting from completed epoch count: {completed_epochs}")
    print(f"Training will run up to epoch {EPOCHS}.")

    # Preserve the best validation loss from the earlier run.
    previous_best_val_loss = min(
        (float(row["val_loss"]) for row in previous_history
         if row.get("val_loss")),
        default=float("inf")
    )

    # Save the best model and a resumable latest checkpoint.
    best_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(BEST_MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    )
    best_checkpoint.best = previous_best_val_loss

    latest_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(LATEST_MODEL_PATH),
        save_best_only=False,
        save_freq="epoch",
        verbose=1
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        mode="min",
        verbose=1
    )
    early_stopping.best = previous_best_val_loss

    callbacks = [
        best_checkpoint,
        latest_checkpoint,
        early_stopping,
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        ),
        tf.keras.callbacks.CSVLogger(
            str(HISTORY_PATH),
            append=HISTORY_PATH.exists()
        )
    ]

    if completed_epochs >= EPOCHS:
        print(
            "\nThe history already contains 40 or more epochs. "
            "Increase EPOCHS if you want to train further."
        )
        return

    # Continue training rather than restarting the epoch counter.
    print("\nStarting/resuming training...")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=completed_epochs,
        epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1
    )

    # Combine earlier history with the new training results.
    combined_history = read_training_history()

    if combined_history:
        accuracy = [
            float(row["accuracy"]) for row in combined_history
        ]
        val_accuracy = [
            float(row["val_accuracy"]) for row in combined_history
        ]
        loss = [float(row["loss"]) for row in combined_history]
        val_loss = [
            float(row["val_loss"]) for row in combined_history
        ]
    else:
        accuracy = history.history.get("accuracy", [])
        val_accuracy = history.history.get("val_accuracy", [])
        loss = history.history.get("loss", [])
        val_loss = history.history.get("val_loss", [])

    # Accuracy graph
    plt.figure(figsize=(10, 5))
    plt.plot(accuracy, label="Training Accuracy")
    plt.plot(val_accuracy, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("EfficientNetB0 Training and Validation Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(ACCURACY_PLOT_PATH, dpi=300, bbox_inches="tight")
    plt.close()

    # Loss graph
    plt.figure(figsize=(10, 5))
    plt.plot(loss, label="Training Loss")
    plt.plot(val_loss, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("EfficientNetB0 Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(LOSS_PLOT_PATH, dpi=300, bbox_inches="tight")
    plt.close()

    print("\nTraining session finished.")
    print(f"Best model: {BEST_MODEL_PATH}")
    print(f"Latest checkpoint: {LATEST_MODEL_PATH}")
    print(f"Training history: {HISTORY_PATH}")
    print(f"Accuracy graph: {ACCURACY_PLOT_PATH}")
    print(f"Loss graph: {LOSS_PLOT_PATH}")


if __name__ == "__main__":
    main()
