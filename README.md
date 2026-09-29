# PulmoVision-XAI

### Explainable pneumonia screening from chest X-rays

PulmoVision-XAI is an end-to-end computer vision project that explores how a lightweight **EfficientNetV2-B0** model can classify chest X-rays as `NORMAL` or `PNEUMONIA` while exposing visual evidence behind each prediction.

The project combines transfer learning, class-imbalance-aware training, Grad-CAM visual explanations, and a Gradio interface designed for fast experimentation and clear communication of model behaviour.

> **Research and education only.** This project is not a medical device and must not be used to diagnose, triage, or treat patients.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Explainability](https://img.shields.io/badge/XAI-Grad--CAM-0B7285)](https://arxiv.org/abs/1610.02391)
[![Interface](https://img.shields.io/badge/UI-Gradio-FF7C00)](https://www.gradio.app/)

## Why this project stands out

A good medical AI prototype should show more than a label. PulmoVision-XAI focuses on three questions:

- **Can the model classify the image?** EfficientNetV2-B0 is fine-tuned for binary chest X-ray classification.
- **Where is the model looking?** Grad-CAM produces a heatmap and an overlay on the input image.
- **How can a person inspect it?** A Gradio workflow returns the original image, attention map, combined view, confidence, and structured explanation in one place.

## Key capabilities

- Binary classification: `NORMAL` vs `PNEUMONIA`
- Transfer learning with pretrained EfficientNetV2-B0 from `timm`
- Image augmentation: rotation, horizontal flip, affine translation, resize, and normalization
- Train/validation split from the training set plus a separate official test set
- Weighted sampling and optional class weights for imbalanced data
- Evaluation with accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, and ROC curve
- Grad-CAM explainability for model attention analysis
- Gradio demo with visual outputs and a structured ontology-inspired explanation
- GPU support when CUDA is available, with CPU fallback

## Technical overview

```text
Chest X-ray
    |
    v
Resize 224x224 + normalization + training augmentation
    |
    v
EfficientNetV2-B0 backbone
    |
    v
Binary classification head
    |
    +--> NORMAL / PNEUMONIA + confidence
    |
    +--> Grad-CAM heatmap + image overlay
    |
    +--> Structured explanation in the Gradio interface
```

## Dataset

The notebook is configured for the Kaggle **Chest X-Ray Images (Pneumonia)** dataset, organised into `train`, `val`, and `test` folders with `NORMAL` and `PNEUMONIA` classes.

The dataset is not included in this repository. Download it from Kaggle and update `Config.DATASET_PATH` in the notebook to point to the extracted `chest_xray` directory.

Expected structure:

```text
chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/ranimnsr/pulmovision-xai.git
cd pulmovision-xai
```

### 2. Install the main dependencies

```bash
pip install torch torchvision timm numpy pandas matplotlib seaborn scikit-learn pillow tqdm opencv-python gradio
```

A CUDA-enabled PyTorch installation is recommended for training but is not required for exploration or inference.

### 3. Run the notebook

Open `pulmovision_xai.ipynb` in Jupyter or VS Code, update the dataset path, and execute the cells in order. The final section launches the Gradio interface inline.

## Demo workflow

1. Upload a chest X-ray image.
2. Click **Analyze**.
3. Review the predicted class and confidence.
4. Compare the original image, Grad-CAM heatmap, and overlay.
5. Read the structured explanation and interpret it as model output, not clinical advice.

## Reproducibility notes

- Input resolution: `224 x 224`
- Batch size: `32`
- Training schedule: `30` epochs configured by default
- Learning rate: `2e-4`
- Validation split: `20%` of the training folder
- Classes: `NORMAL`, `PNEUMONIA`
- Device: CUDA when available, otherwise CPU

Reported metrics should be generated from a fresh run of the notebook and recorded here only with the exact configuration, split, and checkpoint used.

## Limitations and responsible use

- Dataset shift, acquisition differences, and demographic bias can affect performance.
- A confidence score is not a probability of disease and does not establish clinical validity.
- Grad-CAM is an interpretability aid, not proof that the highlighted region is medically meaningful.
- The ontology-style text is generated from model outputs and should not be treated as a medical report.
- External clinical validation, calibration, subgroup analysis, and prospective testing are outside the current scope.

## Roadmap

- [ ] Add a standalone inference script and model checkpoint management
- [ ] Add deterministic seeds and experiment configuration files
- [ ] Track experiments with validation and test artefacts
- [ ] Add calibration curves and subgroup evaluation
- [ ] Package the demo as a reproducible web application
- [ ] Add automated tests for preprocessing and inference

## Project structure

```text
.
├── pulmovision_xai.ipynb   # Training, evaluation, Grad-CAM, and Gradio demo
└── README.md               # Project documentation
```

## Author

Built by [Ranim Nsiri](https://github.com/ranimnsr) as a practical deep learning and explainable AI project.

## License

No license has been selected yet. Add a license before accepting external contributions or redistributing the project.
