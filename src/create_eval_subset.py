
from pathlib import Path
import pandas as pd

# ==================================
# CONFIGURATION
# ==================================

SPLIT_DIR = Path("dataset/splits")
OUTPUT_DIR = Path("dataset/subset_11k/splits")

MAX_IMAGES_PER_CLASS = 300
RANDOM_STATE = 42

# ==================================
# CREATE VALIDATION AND TESTING
# ==================================

for split_name in ["validation", "test"]:

    source_csv = SPLIT_DIR / f"{split_name}.csv"
    output_csv = OUTPUT_DIR / f"{split_name}.csv"

    df = pd.read_csv(source_csv)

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

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(output_csv, index=False)

    print(f"\n{split_name.upper()} SUBSET")
    print("Total images:", len(subset))
    print("Total classes:", subset["label"].nunique())
