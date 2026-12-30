
from pathlib import Path
import pandas as pd

# ==================================
# CONFIGURATION
# ==================================

SOURCE_CSV = Path("dataset/splits/train.csv")
OUTPUT_CSV = Path("dataset/subset_11k/splits/train.csv")

MAX_IMAGES_PER_CLASS = 300
RANDOM_STATE = 42

# ==================================
# LOAD DATASET
# ==================================

df = pd.read_csv(SOURCE_CSV)

print("Original dataset:", len(df))
print("Original classes:", df["label"].nunique())

# ==================================
# STRATIFIED SAMPLING
# ==================================

sampled_groups = []

for label, group in df.groupby("label"):
    sampled_group = group.sample(
        n=min(len(group), MAX_IMAGES_PER_CLASS),
        random_state=RANDOM_STATE
    )

    sampled_groups.append(sampled_group)

subset = pd.concat(
    sampled_groups,
    ignore_index=True
)

# ==================================
# SAVE DATASET
# ==================================

OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

subset.to_csv(OUTPUT_CSV, index=False)

print("\nSubset successfully created!")
print("Total images:", len(subset))
print("Total classes:", subset["label"].nunique())

print("\nImage count per class:")
print(subset["label"].value_counts().sort_index())
