# Plant Disease Detection

A web-based plant disease detection application powered by Deep Learning and Convolutional Neural Networks (CNN). This project classifies plant leaf images into 38 disease and healthy categories using MobileNetV2.

## Project Overview

Plant diseases can significantly affect agricultural productivity. Early identification of plant diseases can help support better crop monitoring and management.

This project develops an image classification system that identifies plant leaf conditions through an image uploaded by the user.

Two pretrained CNN architectures, MobileNetV2 and VGG16, were trained and evaluated. MobileNetV2 was selected as the primary model for the Flask web application based on its test accuracy.

## Features

- Upload plant leaf images.
- Detect plant diseases using MobileNetV2.
- Classify images into 38 categories.
- Display predicted class and confidence score.
- Provide feedback when an image is not recognized.
- Simple web interface built with Flask.

## Technologies Used

- Python
- TensorFlow / Keras
- Flask
- MobileNetV2
- VGG16
- NumPy
- Pandas
- Matplotlib
- Pillow
- HTML and CSS

## Dataset

The project uses a subset of the PlantVillage dataset.

Dataset details:

- Number of classes: 38
- Training images: 10,968
- Validation images: 6,589
- Testing images: 6,590
- Image size: 224 × 224 pixels

The dataset contains healthy and diseased leaf images from different plant species.

The dataset is not included in this repository.

## Model Architecture

Two pretrained CNN architectures were evaluated:

### 1. MobileNetV2

- Pretrained on ImageNet.
- Feature extraction using a frozen convolutional base.
- Global Average Pooling.
- Dropout layer (0.3).
- Softmax output layer with 38 classes.

### 2. VGG16

- Pretrained on ImageNet.
- Feature extraction using a frozen convolutional base.
- Global Average Pooling.
- Dropout layer (0.3).
- Softmax output layer with 38 classes.

Both models were trained for 5 epochs using the same dataset split.

## Model Evaluation

The models were evaluated using the test dataset.

| Model | Test Accuracy |
|---|---:|
| MobileNetV2 | 92.84% |
| VGG16 | 92.05% |

MobileNetV2 achieved the higher test accuracy and was selected as the primary model for the web application.

### Model Comparison

![Model Comparison](results/subset_11k/model_comparison_chart.png)

### MobileNetV2 Training Performance

![MobileNetV2 Training](results/subset_11k/mobilenetv2_training_visualization.png)

### MobileNetV2 Confusion Matrix

![MobileNetV2 Confusion Matrix](results/subset_11k/mobilenetv2_confusion_matrix.png)

## Project Structure

```text
plant-disease-detection/
├── app/
│   ├── app.py
│   ├── static/
│   │   ├── css/
│   │   ├── images/
│   │   └── uploads/
│   └── templates/
│       └── index.html
├── notebooks/
│   └── plant_disease_subset_11k.ipynb
├── results/
│   └── subset_11k/
├── src/
│   ├── mobilenet_model.py
│   ├── vgg16_model.py
│   ├── data_loader.py
│   └── preprocessing.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/visca-sekar/plant-disease-detection.git
cd plant-disease-detection
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate the environment:

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the model files

The trained MobileNetV2 weights are stored separately and are not included in this GitHub repository.

Place the trained weights file at:

```text
models/subset_11k/mobilenetv2_subset11k_weights.npz
```

The class names file is available in the `results/subset_11k/` directory.

## Running the Application

Run the Flask application from the project root:

```bash
python app/app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5000
```

Upload a plant leaf image to view the prediction result.

## Limitations

- The model is trained on a subset of the PlantVillage dataset.
- Predictions may be less accurate on images that differ significantly from the training data.
- The confidence threshold is a simple heuristic and does not guarantee reliable detection of every image outside the supported classes.
- The application is intended for educational and research purposes, not as a replacement for professional agricultural diagnosis.

## Author

Developed as a Deep Learning project.

**GitHub:** [visca-sekar](https://github.com/visca-sekar)