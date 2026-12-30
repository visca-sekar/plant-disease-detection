
from pathlib import Path
import json
import pandas as pd
import tensorflow as tf

# Configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
NUM_CLASSES = 38
SEED = 42

# Dataset split files
SPLIT_DIR = Path("dataset/subset_11k/splits")
TRAIN_CSV = SPLIT_DIR / "train.csv"
VAL_CSV = SPLIT_DIR / "validation.csv"
TEST_CSV = SPLIT_DIR / "test.csv"

CLASS_NAMES_PATH = Path("results/class_names.json")


def load_dataframe(csv_path):
    df = pd.read_csv(csv_path)

    paths = df["image_path"].values
    labels = df["label"].values

    return paths, labels


def create_dataset(csv_path, training=False):
    paths, labels = load_dataframe(csv_path)

    # Load class names
    with open(CLASS_NAMES_PATH, "r") as file:
        class_names = json.load(file)

    # Convert class names into integer labels
    class_to_index = {
        name: index for index, name in enumerate(class_names)
    }

    label_indices = [
        class_to_index[label] for label in labels
    ]

    # Create TensorFlow dataset
    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, label_indices)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=2000,
            seed=SEED
        )

    def process_image(image_path, label):
        image = tf.io.read_file(image_path)

        image = tf.image.decode_image(
            image,
            channels=3,
            expand_animations=False
        )

        image.set_shape([None, None, 3])

        image = tf.image.resize(
            image,
            IMAGE_SIZE
        )

        image = tf.cast(image, tf.float32)

        return image, label

    dataset = dataset.map(
        process_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


if __name__ == "__main__":
    train_ds = create_dataset(TRAIN_CSV, training=True)
    val_ds = create_dataset(VAL_CSV)
    test_ds = create_dataset(TEST_CSV)

    print("Dataset pipeline successfully created!")
    print("Number of classes:", NUM_CLASSES)

    print(
        "Training batches:",
        tf.data.experimental.cardinality(train_ds).numpy()
    )

    print(
        "Validation batches:",
        tf.data.experimental.cardinality(val_ds).numpy()
    )

    print(
        "Testing batches:",
        tf.data.experimental.cardinality(test_ds).numpy()
    )

    for images, labels in train_ds.take(1):
        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)
        print("Image data type:", images.dtype)
        print("Minimum label:", tf.reduce_min(labels).numpy())
        print("Maximum label:", tf.reduce_max(labels).numpy())
