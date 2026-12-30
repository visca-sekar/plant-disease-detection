
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import random

# Lokasi dataset
DATASET_DIR = Path(
    r"D:\Plant\Data for Identification of Plant Leaf Diseases Using a 9-layer Deep Convolutional Neural Network\Plant_leave_diseases_dataset_without_augmentation"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Mengambil folder kelas
class_folders = sorted([
    folder for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
    and folder.name != "Background_without_leaves"
])

# Menghitung jumlah gambar setiap kelas
class_counts = {}

for folder in class_folders:
    images = [
        file for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    ]
    class_counts[folder.name] = len(images)

# 1. Visualisasi distribusi kelas
plt.figure(figsize=(16, 10))

plt.barh(
    list(class_counts.keys()),
    list(class_counts.values())
)

plt.xlabel("Number of Images")
plt.ylabel("Plant Disease Classes")
plt.title("Plant Disease Dataset Distribution")
plt.tight_layout()

plt.savefig("results/class_distribution.png", dpi=150)
plt.show()

# 2. Menampilkan contoh gambar
selected_classes = random.sample(class_folders, 9)

plt.figure(figsize=(12, 10))

for i, folder in enumerate(selected_classes):
    images = [
        file for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    image_path = random.choice(images)

    image = Image.open(image_path).convert("RGB")

    plt.subplot(3, 3, i + 1)
    plt.imshow(image)
    plt.title(folder.name.replace("___", "\n"), fontsize=8)
    plt.axis("off")

plt.suptitle("Sample Images from Plant Disease Dataset")
plt.tight_layout()

plt.savefig("results/sample_images.png", dpi=150)
plt.show()

# 3. Memeriksa ukuran gambar
sample_image_path = next(
    file
    for folder in class_folders
    for file in folder.iterdir()
    if file.is_file()
    and file.suffix.lower() in IMAGE_EXTENSIONS
)

sample_image = Image.open(sample_image_path)

print("Sample image:", sample_image_path.name)
print("Image size:", sample_image.size)
print("Image format:", sample_image.format)
print("Total classes:", len(class_counts))
print("Total images:", sum(class_counts.values()))
