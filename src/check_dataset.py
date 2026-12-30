from pathlib import Path

# Lokasi dataset asli
DATASET_DIR = Path(
    r"D:\Plant\Data for Identification of Plant Leaf Diseases Using a 9-layer Deep Convolutional Neural Network\Plant_leave_diseases_dataset_without_augmentation"
)

# Ekstensi gambar
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Mengambil semua folder kelas
class_folders = sorted([
    folder for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
    and folder.name != "Background_without_leaves"
])

print("=" * 60)
print("PLANT DISEASE DATASET INFORMATION")
print("=" * 60)

total_images = 0

for folder in class_folders:
    image_count = sum(
        1 for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    )

    total_images += image_count

    print(f"{folder.name}: {image_count} images")

print("=" * 60)
print(f"Total classes : {len(class_folders)}")
print(f"Total images  : {total_images}")
print("=" * 60)