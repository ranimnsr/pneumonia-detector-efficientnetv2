# Pneumonia Detector with EfficientNetV2

## 📋 Project Overview

This project implements a **deep learning model for automated pneumonia detection** from chest X-ray images using **EfficientNetV2-B0** architecture with transfer learning. The model classifies X-ray images into two categories: **NORMAL** and **PNEUMONIA**.

### Key Features
- ✓ Transfer learning with EfficientNetV2-B0 (pre-trained on ImageNet)
- ✓ Focal Loss for handling class imbalance
- ✓ Data augmentation for improved generalization
- ✓ Comprehensive evaluation metrics (Accuracy, Precision, Recall, F1, AUC)
- ✓ Visualization of results (confusion matrix, ROC curve, training curves)
- ✓ 80/20 train-validation split with official test set

---

## 🏗️ Model Architecture

```
EfficientNetV2-B0 Backbone (ImageNet Pre-trained)
    ↓
Custom Classification Head:
    ├─ Linear(1280 → 256)
    ├─ ReLU Activation
    ├─ BatchNormalization
    ├─ Dropout(0.5)
    └─ Output Layer(256 → 2 classes)
```

### Architecture Details
- **Backbone**: EfficientNetV2-B0 (1.66M parameters)
  - Pre-trained on ImageNet
  - Initial layers frozen for transfer learning
  
- **Custom Head**: Added trainable layers
  - Dense layer for feature extraction
  - Batch normalization for stable training
  - Dropout for regularization
  - Binary classification output

---

## 📊 Dataset

### Structure
```
chest_xray/
├── train/
│   ├── NORMAL/     (5,216 images)
│   └── PNEUMONIA/  (3,875 images)
├── test/
│   ├── NORMAL/     (234 images)
│   └── PNEUMONIA/  (390 images)
└── val/
    ├── NORMAL/     
    └── PNEUMONIA/  
```

### Data Split Strategy
- **Training Set**: 80% of train folder (7,216 images total)
- **Validation Set**: 20% of train folder (1,791 images total)
- **Test Set**: Official test folder (624 images - kept separate)

### Preprocessing
- Image size: 224×224 pixels
- Normalization: ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225]

### Data Augmentation (Training Only)
- Random rotation (±15 degrees)
- Random horizontal flip
- Random affine transformation (translation)

---

## ⚙️ Configuration

```python
NUM_EPOCHS = 30
BATCH_SIZE = 32
IMG_SIZE = 224
LEARNING_RATE = 2e-4
OPTIMIZER = Adam
LOSS_FUNCTION = Focal Loss (alpha=0.6, gamma=2.0)
```

### Why Focal Loss?
Focal Loss addresses class imbalance by assigning higher weight to hard-to-classify examples:
- **α=0.6**: Weighting factor for class balance
- **γ=2.0**: Focusing parameter to emphasize difficult examples

---

## 📈 Training Process

1. **Data Loading**: Load and split dataset with augmentation
2. **Model Creation**: Initialize EfficientNetV2-B0 with custom head
3. **Training Loop**: Train for 30 epochs with validation at each epoch
4. **Best Model Saving**: Save model weights with lowest validation loss
5. **Evaluation**: Evaluate on official test set
6. **Visualization**: Generate confusion matrix, ROC curve, and training curves

---

## 📊 Evaluation Metrics

The model is evaluated using multiple metrics:

| Metric | Description |
|--------|-------------|
| **Accuracy** | Overall correctness of predictions |
| **Precision** | True positives / (True positives + False positives) |
| **Recall** | True positives / (True positives + False negatives) |
| **F1 Score** | Harmonic mean of Precision and Recall |
| **AUC** | Area Under the ROC Curve (0-1 scale) |

---

## 🚀 Usage

### Requirements
```bash
torch>=1.9.0
torchvision>=0.10.0
timm>=0.4.12
numpy>=1.19.0
matplotlib>=3.3.0
seaborn>=0.11.0
scikit-learn>=0.24.0
Pillow>=8.0.0
tqdm>=4.50.0
```

### Installation
```bash
pip install torch torchvision timm numpy matplotlib seaborn scikit-learn Pillow tqdm
```

### Running the Project
```python
# The notebook contains the complete pipeline:
# 1. Import libraries
# 2. Configure parameters
# 3. Explore dataset
# 4. Create data loaders
# 5. Build model
# 6. Train model
# 7. Evaluate on test set
# 8. Visualize results

# Execute the main() function at the end of the notebook
if __name__ == "__main__":
    main()
```

---

## 📁 Project Structure

```
pneumonia-detector-efficientnetv2/
├── version-finale (5).ipynb          # Main notebook with complete pipeline
├── README.md                          # This file
├── best_model_weights.pth            # Best model (generated during training)
└── pneumonia_detector_final.pth      # Final model (generated after training)
```

---

## 📝 Code Structure

### Key Functions

1. **`explore_dataset()`** - Dataset statistics and analysis
2. **`create_data_transforms()`** - Image preprocessing and augmentation
3. **`create_data_loaders()`** - Create train/validation/test DataLoaders
4. **`PneumoniaDetectorEfficientNetV2`** - Model class with custom architecture
5. **`FocalLoss`** - Custom loss function for class imbalance
6. **`train_epoch()`** - Single epoch training
7. **`validate()`** - Validation loop
8. **`train_model()`** - Complete training pipeline
9. **`evaluate_model()`** - Model evaluation on test set
10. **Visualization functions** - Plot results (curves, confusion matrix, ROC)

---

## 🎯 Results Summary

The model generates:
- ✓ Classification report with precision, recall, F1-score per class
- ✓ Confusion matrix heatmap
- ✓ Training and validation loss curves
- ✓ Training and validation accuracy curves
- ✓ ROC-AUC curve
- ✓ Sample predictions visualization
- ✓ Saved model weights for inference

---

## 🔧 Customization

You can modify these parameters in the `Config` class:

```python
# Change epochs
NUM_EPOCHS = 50

# Adjust batch size
BATCH_SIZE = 64

# Modify learning rate
LEARNING_RATE = 1e-4

# Change image size
IMG_SIZE = 256

# Adjust Focal Loss parameters
# In create_optimizer_and_loss():
criterion = FocalLoss(alpha=0.7, gamma=3.0)
```

---

## 📚 References

- **EfficientNetV2**: [Tan & Le, 2021](https://arxiv.org/abs/2104.14294)
- **Focal Loss**: [Lin et al., 2017](https://arxiv.org/abs/1708.02002)
- **Dataset**: Chest X-ray Pneumonia Dataset (Kaggle)

---

## 👨‍💼 Project Information

- **Framework**: PyTorch
- **Model**: EfficientNetV2-B0
- **Task**: Binary Classification (NORMAL vs PNEUMONIA)
- **Loss Function**: Focal Loss with α=0.6, γ=2.0
- **Optimization**: Adam optimizer with learning rate 2e-4

---

## 📞 Notes

- The model uses transfer learning to leverage pre-trained ImageNet weights
- Focal Loss is specifically designed to handle class imbalance in medical imaging
- All images are normalized to 224×224 pixels before processing
- The best model is saved based on validation loss during training
- Data augmentation is applied only during training to prevent overfitting

---

**Created**: 2026  
**Status**: Complete and ready for evaluation
