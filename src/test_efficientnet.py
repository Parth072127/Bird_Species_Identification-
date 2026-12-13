
import tensorflow as tf


def main():
    print("TensorFlow version:", tf.__version__)

    model = tf.keras.applications.EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3),
    )

    print("EfficientNetB0 loaded successfully.")
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    print("Total backbone layers:", len(model.layers))
    print("Trainable layers:", sum(
        layer.trainable for layer in model.layers
    ))


if __name__ == "__main__":
    main()
