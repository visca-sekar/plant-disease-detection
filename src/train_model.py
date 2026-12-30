from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import json
import gc
from pathlib import Path

import pandas as pd
import tensorflow as tf

from data_loader import create_dataset, TRAIN_CSV, VAL_CSV
from mobilenet_model import build_mobilenetv2
from vgg16_model import build_vgg16


# ==============================
# CONFIGURATION
# ==============================

EPOCHS = 5

MODEL_DIR = Path("models/subset_11k")
RESULT_DIR = Path("results/subset_11k")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================
# LOAD DATASET
# ==============================

print("Loading training dataset...")

train_ds = create_dataset(TRAIN_CSV, training=True)
val_ds = create_dataset(VAL_CSV)

class_names = sorted(
    pd.read_csv(TRAIN_CSV)["label"].unique().tolist()
)

with open(RESULT_DIR / "subset_11k_class_names.json", "w") as file:
    json.dump(class_names, file, indent=4)

print("Number of classes:", len(class_names))
print("Training dataset ready!")
print("Validation dataset ready!")

# ==============================
# CLASS WEIGHT
# ==============================

class_to_index = {
    name: index
    for index, name in enumerate(class_names)
}

train_labels = pd.read_csv(TRAIN_CSV)["label"].map(class_to_index).values

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(class_names)),
    y=train_labels
)

class_weights = {
    index: weight
    for index, weight in enumerate(class_weights)
}

print("Class weighting successfully calculated!")

# ==============================
# TRAINING FUNCTION
# ==============================

def train_model(model_name, model):

    print("\n" + "=" * 50)
    print(f"TRAINING {model_name}")
    print("=" * 50)

    checkpoint_path = MODEL_DIR / f"{model_name}_subset11k_best.weights.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
    filepath=str(checkpoint_path),
    monitor="val_accuracy",
    save_best_only=True,
    save_weights_only=True,
    mode="max",
    verbose=1
),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=False,
            verbose=1
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weights
    )

    history_df = pd.DataFrame(history.history)

    history_df.to_csv(
        RESULT_DIR / f"{model_name}_history.csv",
        index=False
    )

    print(f"\n{model_name} training completed!")
    print(f"Best model saved at: {checkpoint_path}")

    return history


# ==============================
# TRAIN MOBILENETV2
# ==============================

mobilenet = build_mobilenetv2()

mobilenet_history = train_model(
    "mobilenetv2",
    mobilenet
)

del mobilenet
tf.keras.backend.clear_session()
gc.collect()


# ==============================
# TRAIN VGG16
# ==============================

# vgg16 = build_vgg16()

# vgg16_history = train_model(
#     "vgg16",
#     vgg16
# )

# del vgg16
# tf.keras.backend.clear_session()
# gc.collect()

# ==============================
# FINISHED
# ==============================

print("\n" + "=" * 50)
print("ALL MODEL TRAINING COMPLETED!")
print("=" * 50)
print("Check the models/ and results/ folders.")
