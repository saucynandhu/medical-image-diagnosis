# Medical Image Classification System (Chest X-ray)

A deep learning system built with PyTorch for binary classification of chest X-ray images into **Normal** vs **Pneumonia**. Optimized for macOS (Apple Silicon).

## Project Structure

```text
medical-ai/
├── data/               # Dataset (train, val, test)
├── src/                # Source code
│   ├── dataset.py      # Data loading and preprocessing
│   ├── transforms.py   # Data augmentation and normalization
│   ├── model.py        # ResNet-18 model definition
│   ├── train.py        # Training script
│   ├── evaluate.py     # Evaluation metrics and ROC curves
│   ├── gradcam.py      # Visualizing model focus with Grad-CAM
│   └── predict.py      # Single image inference
├── models/             # Saved models and visualizations
└── requirements.txt    # Project dependencies
```

## Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Dataset**:
   Ensure your data is organized in the `data/` directory as shown in the structure above. The system uses `torchvision.datasets.ImageFolder`.

## Usage

### 1. Training
Train the model for 20 epochs. The script includes:
- Transfer learning with ResNet-18.
- Automatic class weight computation for handling imbalance.
- Fine-tuning (unfreezing layers) after 5 epochs.
- Progress bars using `tqdm`.

```bash
python src/train.py
```
*Outputs: `models/best_model.pth`, `models/training_curves.png`*

### 2. Evaluation
Run evaluation on the test set to see the confusion matrix and ROC curve.

```bash
python src/evaluate.py
```
*Outputs: `models/confusion_matrix.png`, `models/roc_curve.png`*

### 3. Grad-CAM Visualization
Generate heatmaps for 10 random test images to understand what the model focuses on.

```bash
python src/gradcam.py
```
*Outputs: `models/gradcam_samples.png`*

### 4. Single Image Prediction
Predict the class of a specific image.

```bash
python src/predict.py path/to/image.jpeg
```
*Example: `Prediction: PNEUMONIA (confidence: 94.3%)`*

## Key Technical Decisions

- **Device Support**: Uses `mps` (Metal Performance Shaders) for hardware acceleration on Apple Silicon.
- **Class Imbalance**: Handled using `WeightedRandomSampler` in the DataLoader and `compute_class_weight` in the loss function.
- **Stability**: `num_workers=0` is used in DataLoaders to avoid common multiprocessing errors on macOS.
- **Visualizations**: All plots and heatmaps are saved to disk using `plt.savefig()` instead of interactive windows for compatibility.
- **Architecture**: ResNet-18 with ImageNet weights, initially frozen and then fine-tuned.
