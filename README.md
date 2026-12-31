# PlantCare AI — Plant Disease Detection

A web-based plant disease detection application powered by Deep Learning and Convolutional Neural Networks (CNN). PlantCare AI classifies plant leaf images into 38 healthy and disease categories using two pretrained models: MobileNetV2 and VGG16.

## 1. Project Overview

Plant diseases can significantly affect agricultural productivity. Early identification of plant diseases can help support better crop monitoring and management.

PlantCare AI is developed to identify potential plant diseases through uploaded leaf images. The application uses two deep learning models to analyze the same image and display their predictions and confidence scores side by side.

The two models were trained and evaluated using the same dataset split to provide a fair performance comparison.

## 2. Features

- Upload plant leaf images in JPG, JPEG, and PNG formats.
- Analyze images using MobileNetV2 and VGG16.
- Classify images into 38 plant categories.
- Display predictions and confidence scores from both models.
- Compare the predictions of two deep learning architectures.
- Display an image-not-recognized message when confidence is below 50%.
- Responsive web interface with light and dark themes.
- Camera interface for capturing plant images.

## 3. Technologies Used

- Python
- TensorFlow and Keras
- Flask
- MobileNetV2
- VGG16
- NumPy
- Pandas
- Matplotlib
- Pillow
- HTML, CSS, and JavaScript
- Railway for deployment
- Git and GitHub for version control

## 4. Dataset

The project uses a subset of the PlantVillage dataset for plant leaf image classification.

### Dataset Details

| Description | Value |
|---|---:|
| Total images | 24,147 |
| Number of classes | 38 |
| Training images | 10,968 |
| Validation images | 6,589 |
| Testing images | 6,590 |
| Image dimensions | 224 × 224 pixels |

The dataset contains images of healthy and diseased leaves from different plant species.

The dataset was divided into training, validation, and testing sets. Both models use the same data split for performance comparison.

The dataset files are not included in this repository.

## 5. Data Preprocessing

The preprocessing pipeline includes:

1. Loading image paths and labels from CSV files.
2. Reading and converting images into RGB format.
3. Resizing images to 224 × 224 pixels.
4. Converting images into numerical arrays.
5. Applying model-specific preprocessing functions.

MobileNetV2 and VGG16 use their respective preprocessing functions to prepare image inputs.

## 6. Model Architecture

Two pretrained CNN architectures were implemented and evaluated.

### 6.1 MobileNetV2

MobileNetV2 is a lightweight convolutional neural network architecture designed to provide efficient image feature extraction.

Configuration:

- Pretrained weights from ImageNet.
- Frozen convolutional base during initial training.
- Global Average Pooling.
- Dropout rate of 0.3.
- Dense output layer with 38 neurons.
- Softmax activation.
- Adam optimizer with a learning rate of 0.001.
- Sparse categorical crossentropy loss.
- Training duration: 5 epochs.

### 6.2 VGG16

VGG16 is a deeper convolutional neural network architecture that uses stacked convolutional layers for image feature extraction.

Configuration:

- Pretrained weights from ImageNet.
- Frozen convolutional base during initial training.
- Global Average Pooling.
- Dropout rate of 0.3.
- Dense output layer with 38 neurons.
- Softmax activation.
- Adam optimizer with a learning rate of 0.001.
- Sparse categorical crossentropy loss.
- Training duration: 5 epochs.

Both models use transfer learning and were trained with the same dataset split.

## 7. Model Evaluation and Comparison

Both models were evaluated using the same test dataset containing 6,590 images.

### 7.1 Performance Comparison

| Evaluation Metric | MobileNetV2 | VGG16 |
|---|---:|---:|
| Test Accuracy | **92.84%** | 92.05% |
| Macro Precision | 91.56% | **92.28%** |
| Macro Recall | **93.29%** | 92.13% |
| Macro F1-Score | **92.08%** | 91.90% |
| Weighted Precision | **93.33%** | 92.58% |
| Weighted Recall | **92.84%** | 92.05% |
| Weighted F1-Score | **92.92%** | 92.04% |

### 7.2 Performance Analysis

MobileNetV2 achieved a test accuracy of 92.84%, while VGG16 achieved 92.05%.

MobileNetV2 performed better in test accuracy by approximately 0.79 percentage points. It also achieved higher macro recall and macro F1-score.

VGG16 achieved slightly higher macro precision, indicating that its precision across classes was marginally better.

Based on the overall evaluation results, MobileNetV2 was selected as the primary model, while VGG16 was retained as a comparative model in the web application.

### 7.3 Training and Evaluation Visualizations

**Model Comparison**

![Model Comparison](results/subset_11k/model_comparison_chart.png)

**MobileNetV2 Training Performance**

![MobileNetV2 Training](results/subset_11k/mobilenetv2_training_visualization.png)

**VGG16 Training Performance**

![VGG16 Training](results/subset_11k/vgg16_training_visualization.png)

**MobileNetV2 Confusion Matrix**

![MobileNetV2 Confusion Matrix](results/subset_11k/mobilenetv2_confusion_matrix.png)

**VGG16 Confusion Matrix**

![VGG16 Confusion Matrix](results/subset_11k/vgg16_confusion_matrix.png)

## 8. Web Application Implementation

The application is developed using Flask.

### Application Workflow

1. The user uploads a plant leaf image.
2. The application validates the uploaded file.
3. The image is converted to RGB and resized to 224 × 224 pixels.
4. The same processed image is passed to MobileNetV2 and VGG16.
5. Each model generates a prediction and confidence score.
6. The application displays both results for comparison.

A confidence threshold of 50% is used as a simple heuristic to display an image-not-recognized message. This threshold is not a comprehensive out-of-distribution detection method.

## 9. Project Structure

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
├── models/
│   └── subset_11k/
│       ├── mobilenetv2_subset11k_weights.npz
│       └── vgg16_subset11k_weights.npz
├── notebooks/
│   └── plant_disease_subset_11k.ipynb
├── results/
│   └── subset_11k/
│       ├── model_comparison.csv
│       ├── model_comparison_chart.png
│       ├── mobilenetv2_classification_report.csv
│       ├── mobilenetv2_confusion_matrix.png
│       ├── mobilenetv2_evaluation_summary.csv
│       ├── mobilenetv2_history.csv
│       ├── mobilenetv2_training_visualization.png
│       ├── vgg16_classification_report.csv
│       ├── vgg16_confusion_matrix.png
│       ├── vgg16_evaluation_summary.csv
│       ├── vgg16_history.csv
│       ├── vgg16_training_visualization.png
│       └── subset_11k_class_names.json
├── src/
│   ├── mobilenet_model.py
│   ├── vgg16_model.py
│   ├── data_loader.py
│   └── preprocessing.py
├── requirements.txt
├── Procfile
├── .python-version
├── .gitignore
└── README.md
```

## 10. Installation and Setup

### 10.1 Clone the Repository

```bash
git clone https://github.com/visca-sekar/plant-disease-detection.git
cd plant-disease-detection
```

### 10.2 Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 10.3 Install Dependencies

```bash
pip install -r requirements.txt
```

### 10.4 Prepare Model Files

The trained model weight files are stored in the repository under:

```text
models/subset_11k/
```

Required files:

- `mobilenetv2_subset11k_weights.npz`
- `vgg16_subset11k_weights.npz`

The class names file is located at:

```text
results/subset_11k/subset_11k_class_names.json
```

The application loads the model architectures and restores their trained weights from these files.

## 11. Running the Application

Run the Flask application from the project root:

```bash
python app/app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5000
```

Upload a plant leaf image to view and compare predictions from both models.

## 12. Live Demo

**PlantCare AI — Live Application**

https://web-production-a40cf9e4.up.railway.app

**GitHub Repository**

https://github.com/visca-sekar/plant-disease-detection

## 13. Limitations

- The models are trained on a subset of the PlantVillage dataset.
- Predictions may be less accurate on images that differ significantly from the training data.
- The confidence threshold is a simple heuristic and does not guarantee reliable detection of images outside the supported classes.
- The models may produce different predictions for the same image.
- The application is intended for educational and research purposes, not as a replacement for professional agricultural diagnosis.

## 14. Author

Developed as a Deep Learning project.

**GitHub:** https://github.com/visca-sekar