
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Lokasi dataset asli
DATASET_DIR = Path(
    r"D:\Plant\Data for Identification of Plant Leaf Diseases Using a 9-layer Deep Convolutional Neural Network\Plant_leave_diseases_dataset_without_augmentation"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Mengumpulkan path gambar dan label
records = []

# Ambil semua folder kelas, termasuk Background_without_leaves
class_folders = sorted([
    folder for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
    and folder.name != "Background_without_leaves"
])

for folder in class_folders:
    for image_path in folder.iterdir():
        if (
            image_path.is_file()
            and image_path.suffix.lower() in IMAGE_EXTENSIONS
        ):
            records.append({
                "image_path": str(image_path),
                "label": folder.name
            })

df = pd.DataFrame(records)

print("Total images:", len(df))
print("Total classes:", df["label"].nunique())

print("\nImage count per class:")
print(df["label"].value_counts().sort_index())

# Split pertama: 70% training, 30% sisa
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["label"]
)

# Split kedua: 15% validation, 15% testing
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label"]
)

# Simpan daftar pembagian dataset
output_dir = Path("dataset/splits")
output_dir.mkdir(parents=True, exist_ok=True)

train_df.to_csv(output_dir / "train.csv", index=False)
val_df.to_csv(output_dir / "validation.csv", index=False)
test_df.to_csv(output_dir / "test.csv", index=False)

print("\nDataset Split Results")
print("---------------------")
print(f"Training   : {len(train_df)} images")
print(f"Validation : {len(val_df)} images")
print(f"Testing    : {len(test_df)} images")

print("\nNumber of classes in each split:")
print("Training   :", train_df["label"].nunique())
print("Validation :", val_df["label"].nunique())
print("Testing    :", test_df["label"].nunique())

print("\nCSV split files successfully saved!")
