
import tensorflow as tf

from src.config import IMAGE_SIZE, NUM_CLASSES


def build_model(
    num_classes: int = NUM_CLASSES,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> tf.keras.Model:
    """Build an EfficientNetB0 bird-species classifier."""

    inputs = tf.keras.Input(
        shape=(image_size[0], image_size[1], 3),
        name="mel_spectrogram",
    )

    # ImageNet-pretrained feature extractor.
    backbone = tf.keras.applications.EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(image_size[0], image_size[1], 3),
    )

    # Stage 1: train the classification head first.
    backbone.trainable = False

    # EfficientNetB0 includes its expected input rescaling internally.
    features = backbone(inputs, training=False)

    features = tf.keras.layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(features)

    features = tf.keras.layers.Dropout(
        0.3,
        name="dropout",
    )(features)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="species_probabilities",
    )(features)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="bird_species_efficientnetb0",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model
