import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import gzip
import struct
import urllib.request
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def download_mnist(url, filename, data_dir='./data'):
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, filename)
    if not os.path.exists(filepath):
        print(f"Downloading {filename}...")
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response, open(filepath, 'wb') as out_file:
            out_file.write(response.read())
    return filepath


def load_mnist_images(filename):
    with gzip.open(filename, 'rb') as f:
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows, cols)
    return images


def load_mnist_labels(filename):
    with gzip.open(filename, 'rb') as f:
        magic, num = struct.unpack('>II', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class MNIST_CNN(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.conv1 = ConvBlock(1, 32)
        self.conv2 = ConvBlock(32, 64)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout2d(0.25)
        
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.pool(x)
        x = self.dropout1(x)
        x = x.view(-1, 64 * 7 * 7)
        x = self.dropout2(self.relu1(self.bn1(self.fc1(x))))
        return self.fc2(x)


def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct = 0, 0
    
    for data, target in tqdm(loader, desc="Training", leave=False):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
    
    return total_loss / len(loader), 100. * correct / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct = 0, 0
    
    for data, target in tqdm(loader, desc="Testing", leave=False):
        data, target = data.to(device), target.to(device)
        output = model(data)
        total_loss += criterion(output, target).item()
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
    
    return total_loss / len(loader), 100. * correct / len(loader.dataset)


def plot_architecture():
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.text(0.5, 0.95, "MNIST CNN Architecture", ha='center', va='top', fontsize=14, fontweight='bold')
    
    layers = [
        "Input\n(1x28x28)",
        "Conv2d(1→32)\n+ BatchNorm\n+ ReLU",
        "Conv2d(32→64)\n+ BatchNorm\n+ ReLU",
        "MaxPool2d\n(2x2)",
        "Dropout\n(0.25)",
        "Linear\n(3136→128)\n+ BatchNorm\n+ ReLU",
        "Dropout\n(0.5)",
        "Linear\n(128→10)",
        "Output\n(10 classes)"
    ]
    
    positions = [(0.5, 0.85), (0.5, 0.72), (0.5, 0.59), (0.5, 0.46), 
                 (0.5, 0.38), (0.5, 0.28), (0.5, 0.18), (0.5, 0.08), (0.5, -0.02)]
    
    for i, (layer, pos) in enumerate(zip(layers, positions)):
        bbox = dict(boxstyle="round,pad=0.3", facecolor=plt.cm.Blues(0.2 + 0.1*i), 
                    edgecolor='black', linewidth=1.5)
        ax.annotate(layer, xy=pos, ha='center', va='center', fontsize=9, 
                   bbox=bbox, xycoords='axes fraction')
        if i < len(positions) - 1:
            ax.annotate('', xy=pos[0], xytext=pos[1]-0.08, 
                       arrowprops=dict(arrowstyle='->', color='black'),
                       xycoords='axes fraction', textcoords='axes fraction')
    
    ax.axis('off')
    plt.tight_layout()
    plt.savefig('architecture.png', dpi=150, bbox_inches='tight')
    plt.close()


def main():
    print(f"Using device: {device}")
    
    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = {
        'train-images': 'train-images-idx3-ubyte.gz',
        'train-labels': 'train-labels-idx1-ubyte.gz',
        'test-images': 't10k-images-idx3-ubyte.gz',
        'test-labels': 't10k-labels-idx1-ubyte.gz'
    }
    
    print("Loading MNIST dataset...")
    train_imgs = load_mnist_images(download_mnist(base_url + files['train-images'], files['train-images']))
    train_lbls = load_mnist_labels(download_mnist(base_url + files['train-labels'], files['train-labels']))
    test_imgs = load_mnist_images(download_mnist(base_url + files['test-images'], files['test-images']))
    test_lbls = load_mnist_labels(download_mnist(base_url + files['test-labels'], files['test-labels']))
    
    train_imgs = torch.tensor(train_imgs, dtype=torch.float32).unsqueeze(1) / 255.0
    test_imgs = torch.tensor(test_imgs, dtype=torch.float32).unsqueeze(1) / 255.0
    train_imgs = (train_imgs - 0.1307) / 0.3081
    test_imgs = (test_imgs - 0.1307) / 0.3081
    
    train_dataset = TensorDataset(train_imgs, torch.tensor(train_lbls, dtype=torch.long))
    test_dataset = TensorDataset(test_imgs, torch.tensor(test_lbls, dtype=torch.long))
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
    
    model = MNIST_CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    plot_architecture()
    print("\nArchitecture saved to architecture.png")
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}\n")
    
    train_losses, test_losses = [], []
    train_accs, test_accs = [], []
    
    for epoch in range(1, 11):
        print(f"\nEpoch {epoch}/10")
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
        test_loss, test_acc = evaluate(model, test_loader, criterion)
        scheduler.step()
        
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        
        print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.2f}%")
        print(f"Test  Loss: {test_loss:.4f} | Acc: {test_acc:.2f}%")
    
    torch.save(model.state_dict(), 'mnist_cnn.pth')
    print("\nModel saved to mnist_cnn.pth")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(train_losses, 'b-', label='Train Loss', linewidth=2)
    ax1.plot(test_losses, 'r-', label='Test Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss Curves')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(train_accs, 'g-', label='Train Acc', linewidth=2)
    ax2.plot(test_accs, 'm-', label='Test Acc', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy Curves')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Training curves saved to training_results.png")
    
    print(f"\n{'='*50}")
    print(f"Final Test Accuracy: {test_accs[-1]:.2f}%")
    print(f"Best Test Accuracy: {max(test_accs):.2f}%")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
