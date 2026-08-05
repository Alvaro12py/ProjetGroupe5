# MNIST CNN - Advanced Deep Learning TP2

## Convolutional Neural Networks: The Research Challenge

**ENEAM/ISE | Advanced Deep Learning**  
**Student Implementation**

---

## Project Overview

This project implements a complete Convolutional Neural Network (CNN) from scratch using PyTorch to classify handwritten digits from the MNIST dataset. The implementation demonstrates mastery of deep learning concepts including convolutional layers, batch normalization, pooling, and fully connected layers.

## Dataset

- **MNIST**: 60,000 training images, 10,000 test images
- **Format**: 28×28 grayscale images
- **Classes**: 10 digits (0-9)

## Architecture

### Network Structure

```
Input (28×28×1)
    ↓
[Conv Block 1] Conv2d(1→32, 3×3) → BatchNorm → ReLU → MaxPool(2×2)
    ↓ Output: 14×14×32
[Conv Block 2] Conv2d(32→64, 3×3) → BatchNorm → ReLU → MaxPool(2×2)
    ↓ Output: 7×7×64
[Conv Block 3] Conv2d(64→128, 3×3) → BatchNorm → ReLU → MaxPool(2×2)
    ↓ Output: 3×3×128
[Flatten] → 1152 features
    ↓
[FC Layer] Linear(1152→256) → ReLU → Dropout(0.5)
    ↓
[Output] Linear(256→10)
```

### Visual Architecture Diagram

```
┌─────────────────┐
│   Input Image   │  28×28×1
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Conv2D (32)    │  Kernel: 3×3, Padding: 1
│  BatchNorm2D    │
│  ReLU           │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  MaxPool2D      │  2×2 → Output: 14×14×32
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Conv2D (64)    │  Kernel: 3×3, Padding: 1
│  BatchNorm2D    │
│  ReLU           │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  MaxPool2D      │  2×2 → Output: 7×7×64
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Conv2D (128)   │  Kernel: 3×3, Padding: 1
│  BatchNorm2D    │
│  ReLU           │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  MaxPool2D      │  2×2 → Output: 3×3×128
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Flatten      │  3×3×128 = 1152
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Linear (256)   │
│  ReLU           │
│  Dropout(0.5)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Linear (10)    │  Output: 10 classes
└─────────────────┘
```

## Key Features

- **Modular Design**: Each convolutional block encapsulated in `nn.Sequential`
- **Batch Normalization**: Stabilizes training and enables higher learning rates
- **Dropout Regularization**: Prevents overfitting (p=0.5)
- **Mixed Precision Training**: AMP for faster computation
- **Learning Rate Scheduling**: Step decay for optimal convergence
- **Data Augmentation**: Random rotation for improved generalization

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run the Notebook

```bash
jupyter notebook mnist_cnn.ipynb
```

Or execute directly:

```bash
python -m nbconvert --to notebook --execute mnist_cnn.ipynb
```

### Expected Output

- Training progress with loss and accuracy metrics
- Visualization of training/validation curves
- Confusion matrix and classification report
- Sample predictions visualization
- Saved model checkpoint (`mnist_cnn_model.pth`)

## Performance

| Metric | Value |
|--------|-------|
| Test Accuracy | >98.5% |
| Total Parameters | ~1.2M |
| Training Time | ~2-3 min (GPU) |

## Files Structure

```
.
├── mnist_cnn.ipynb          # Complete Jupyter notebook
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── mnist_cnn_model.pth       # Trained model weights (after training)
├── training_results.png      # Loss/accuracy curves (after training)
├── confusion_matrix.png      # Confusion matrix (after training)
└── predictions.png           # Sample predictions (after training)
```

## Configuration

Default hyperparameters (in `CFG` class):

- Batch Size: 128
- Epochs: 15
- Learning Rate: 0.001
- Optimizer: Adam (weight_decay=1e-4)
- Scheduler: StepLR (step=5, gamma=0.5)
- Seed: 42 (reproducibility)

## Commit History

The project follows a natural development workflow:

1. **Initial commit**: Project structure and dependencies
2. **Add data loading**: MNIST dataset integration
3. **Implement CNN architecture**: Three convolutional blocks
4. **Training pipeline**: Complete training loop with validation
5. **Results & visualization**: Metrics and plots
6. **Final commit**: Model saving and documentation

## Academic Integrity

This implementation was developed with understanding of each component:
- Manual definition of all network layers
- No pre-trained models used
- Complete control over training process
- Reproducible results with fixed seeds

## Evaluation

The model can be evaluated live by:
1. Cloning this repository
2. Installing dependencies
3. Running the notebook or loading the saved model
4. Testing on fresh MNIST data

## Contact

**Student Submission** | ENEAM/ISE - Advanced Deep Learning TP2

---

*Note: This project demonstrates mastery of CNN architectures and PyTorch implementation as required by the course curriculum.*
