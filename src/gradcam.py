
import tensorflow as tf


def generate_gradcam(model, image):
    """
    Generate a Grad-CAM heatmap for a bird species prediction.
    """

    backbone = model.get_layer("efficientnetb0")

    grad_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=[backbone.get_layer(
            "block4c_project_bn").output, backbone.output],
    )

    image = tf.convert_to_tensor(image, dtype=tf.float32)

    if len(image.shape) == 3:
        image = tf.expand_dims(image, axis=0)

    with tf.GradientTape() as tape:
        conv_outputs, backbone_features = grad_model(
            image, training=False
        )

        pooled = model.get_layer("global_average_pooling")(
            backbone_features
        )
        dropped = model.get_layer("dropout")(
            pooled, training=False
        )
        predictions = model.get_layer("species_probabilities")(
            dropped
        )

        predicted_class = tf.argmax(predictions[0])
        class_score = predictions[:, predicted_class]

    gradients = tape.gradient(class_score, conv_outputs)

    if gradients is None:
        raise RuntimeError("Could not calculate Grad-CAM gradients.")

    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * weights,
        axis=-1,
    )

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    return (
        heatmap.numpy(),
        int(predicted_class.numpy()),
        float(predictions[0, predicted_class].numpy()),
    )
