
import tensorflow as tf

from src.model import build_model


def main():
    model = build_model()

    print("Model name:", model.name)
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    print("Total parameters:", f"{model.count_params():,}")
    print(
        "Trainable parameters:",
        f"{sum(tf.size(v).numpy() for v in model.trainable_variables):,}",
    )

    # Test with two dummy spectrogram images.
    dummy_images = tf.random.uniform(
        shape=(2, 224, 224, 3),
        minval=0.0,
        maxval=255.0,
    )

    probabilities = model(dummy_images, training=False)

    print("Prediction shape:", probabilities.shape)
    print(
        "Probability sums:",
        probabilities.numpy().sum(axis=1).round(4).tolist(),
    )

    assert probabilities.shape == (2, 20)
    assert tf.reduce_all(
        tf.abs(tf.reduce_sum(probabilities, axis=1) - 1.0) < 1e-5
    )

    print("\nMODEL TEST PASSED")


if __name__ == "__main__":
    main()
