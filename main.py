import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import IMG_EXTENSIONS
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import matplotlib.pyplot as plt
from PIL import Image
import cv2
from tqdm import tqdm

# Set device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Data Loading and Preprocessing
class FilteredImageFolder(ImageFolder):
    def __init__(self, root, valid_classes, transform=None):
        super().__init__(root=root, transform=transform)
        # Filter samples and targets to only valid_classes
        idxs = [i for i, (path, label) in enumerate(self.samples)
                if self.classes[label] in valid_classes]
        self.samples = [self.samples[i] for i in idxs]
        self.targets = [self.targets[i] for i in idxs]
        self.classes = valid_classes
        self.class_to_idx = {cls: i for i, cls in enumerate(valid_classes)}

class SatelliteDataset(Dataset):
    def __init__(self, root_dir, valid_classes, transform=None):
        self.dataset = FilteredImageFolder(root=root_dir, valid_classes=valid_classes, transform=transform)
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        return self.dataset[idx]

def get_nonempty_classes(data_dir):
    """
    Returns a list of class names that have at least one image in all splits (train, val, test).
    """
    splits = ['train', 'val', 'test']
    split_dirs = [os.path.join(data_dir, split) for split in splits]
    class_sets = []
    for split_dir in split_dirs:
        if not os.path.exists(split_dir):
            continue
        classes = [d for d in os.listdir(split_dir)
                   if os.path.isdir(os.path.join(split_dir, d)) and
                   any(f.lower().endswith(tuple(IMG_EXTENSIONS)) for f in os.listdir(os.path.join(split_dir, d)))]
        class_sets.append(set(classes))
    if not class_sets:
        return []
    return sorted(list(set.intersection(*class_sets)))

def load_data(data_dir, batch_size=32):
    """
    Loads and preprocesses satellite image data for classification.
    Only uses classes that have images in all splits.
    """
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    valid_classes = get_nonempty_classes(data_dir)
    if not valid_classes:
        raise RuntimeError("No valid classes with images in all splits.")
    train_dataset = SatelliteDataset(os.path.join(data_dir, 'train'), valid_classes, transform=transform)
    val_dataset = SatelliteDataset(os.path.join(data_dir, 'val'), valid_classes, transform=transform)
    test_dataset = SatelliteDataset(os.path.join(data_dir, 'test'), valid_classes, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    class_names = valid_classes
    return train_loader, val_loader, test_loader, class_names

# 2. Model Building
class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def build_model(num_classes):
    """
    Builds and returns a CNN model for classification.
    """
    model = SimpleCNN(num_classes)
    return model.to(DEVICE)

# 3. Training and Validation

def train_model(model, train_loader, val_loader, num_epochs=10, lr=1e-3):
    """
    Trains the CNN model and validates on the validation set.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    best_val_acc = 0
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_loss = running_loss / len(train_loader)
        val_acc = evaluate_model(model, val_loader)
        print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}, Val Acc: {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pth')
    print("Training complete. Best Val Acc: {:.4f}".format(best_val_acc))

def evaluate_model(model, data_loader):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    return acc

def test_model(model, test_loader, class_names):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    rec = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)
    print(f"Test Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}")
    print("Confusion Matrix:\n", cm)
    return all_preds, all_labels

# 4. Change Detection

def detect_changes(before_path, after_path, threshold=30):
    """
    Detects changes between two images using simple image differencing and thresholding.
    Returns a heatmap of changes.
    """
    before = cv2.imread(before_path)
    after = cv2.imread(after_path)
    before = cv2.resize(before, (128, 128))
    after = cv2.resize(after, (128, 128))
    diff = cv2.absdiff(before, after)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(after, 0.7, heatmap, 0.3, 0)
    return overlay, mask

# 5. Visualization

def visualize_random_predictions(model, test_loader, class_names, num_images=5):
    model.eval()
    images_shown = 0
    plt.figure(figsize=(15, 5))
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            for i in range(images.size(0)):
                if images_shown >= num_images:
                    plt.show()
                    return
                img = images[i].cpu().permute(1, 2, 0).numpy()
                img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                img = np.clip(img, 0, 1)
                plt.subplot(1, num_images, images_shown+1)
                plt.imshow(img)
                plt.title(f"True: {class_names[labels[i]]}\nPred: {class_names[preds[i]]}")
                plt.axis('off')
                images_shown += 1
    plt.show()

# 6. Main Execution
if __name__ == "__main__":
    # Paths
    data_dir = 'dataset/classification'
    change_dir = 'dataset/change_detection'
    # Load data
    train_loader, val_loader, test_loader, class_names = load_data(data_dir)
    # Build model
    model = build_model(num_classes=len(class_names))
    # Train model
    train_model(model, train_loader, val_loader, num_epochs=10, lr=1e-3)
    # Load best model
    model.load_state_dict(torch.load('best_model.pth', map_location=DEVICE))
    # Test model
    preds, labels = test_model(model, test_loader, class_names)
    # Visualize predictions
    visualize_random_predictions(model, test_loader, class_names, num_images=5)
    # Change detection example
    before_img = os.path.join(change_dir, 'before', 'image1.png')
    after_img = os.path.join(change_dir, 'after', 'image2.png')
    overlay, mask = detect_changes(before_img, after_img)
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title('Change Heatmap Overlay')
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.subplot(1, 2, 2)
    plt.title('Change Mask')
    plt.imshow(mask, cmap='gray')
    plt.axis('off')
    plt.show() 