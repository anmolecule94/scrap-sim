import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

# Correct dataset path
RAW_DATA_DIR = os.path.join("data", "dataset-resized")
PROCESSED_DATA_DIR = os.path.join("data", "processed")

def prepare_data():
    # Define transforms (resize + normalization + augmentation)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Load dataset using torchvision
    dataset = datasets.ImageFolder(RAW_DATA_DIR, transform=transform)
    class_names = dataset.classes
    print(f"Classes found: {class_names}")

    # Train/Val split
    train_idx, val_idx = train_test_split(
        list(range(len(dataset))), test_size=0.2, stratify=dataset.targets, random_state=42
    )

    train_set = torch.utils.data.Subset(dataset, train_idx)
    val_set = torch.utils.data.Subset(dataset, val_idx)

    # Create dataloaders
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=32, shuffle=False)

    return train_loader, val_loader, class_names

if __name__ == "__main__":
    train_loader, val_loader, classes = prepare_data()
    print("✅ Data ready. Classes:", classes)
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
