
import tensorflow as tf

from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.layers import (
    Input,
    GlobalAveragePooling2D,
    Dropout,
    Dense
)
from tensorflow.keras.models import Model


NUM_CLASSES = 38


def build_vgg16():

    inputs = Input(shape=(224, 224, 3))

    # Preprocessing khusus VGG16
    x = preprocess_input(inputs)

    # Load pretrained VGG16
    base_model = VGG16(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers
    base_model.trainable = False

    # Feature extraction
    x = base_model(x, training=False)

    x = GlobalAveragePooling2D()(x)

    x = Dropout(0.3)(x)

    # Classification layer
    outputs = Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = build_vgg16()

    model.summary()

    print("\nVGG16 model successfully created!")
