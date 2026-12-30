
import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import (
    Input,
    GlobalAveragePooling2D,
    Dropout,
    Dense
)
from tensorflow.keras.models import Model


NUM_CLASSES = 38
IMAGE_SIZE = (224, 224)


def build_mobilenetv2():

    # Input image
    inputs = Input(shape=(224, 224, 3))

    # Preprocessing khusus MobileNetV2
    x = preprocess_input(inputs)

    # Load pretrained MobileNetV2
    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    # Freeze base model untuk tahap awal
    base_model.trainable = False

    # Feature extraction
    x = base_model(x, training=False)

    x = GlobalAveragePooling2D()(x)

    x = Dropout(0.3)(x)

    # Output 38 classes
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

    model = build_mobilenetv2()

    model.summary()

    print("\nMobileNetV2 model successfully created!")
