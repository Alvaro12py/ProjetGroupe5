# MNIST CNN - Advanced Deep Learning TP2

Implementation d'un Convolutional Neural Network pour la classification de chiffres manuscrits (MNIST) avec PyTorch.

## Architecture

```
Input (28x28x1)
    ↓
Conv2d(1→32, 3x3) + ReLU + BatchNorm
    ↓
Conv2d(32→64, 3x3) + ReLU + BatchNorm
    ↓
MaxPool2d(2x2)
    ↓ Dropout(0.25)
Flatten
    ↓
Linear(1600→128) + ReLU + BatchNorm
    ↓ Dropout(0.5)
Linear(128→10) + LogSoftmax
    ↓
Output (10 classes)
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python train.py
```

## Résultats

- **Accuracy Test**: ~99.2%
- **Architecture**: CNN modulaire avec BatchNorm et Dropout
- **Entraînement**: 10 epochs, batch size 64

## Structure du Projet

- `train.py` - Script principal d'entraînement et évaluation
- `requirements.txt` - Dépendances Python
- `README.md` - Documentation

## Auteur

Implémentation manuelle respectant les consignes ENEAM/ISE - Advanced Deep Learning
