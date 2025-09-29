import os
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, accuracy_score

def get_transforms(train=True, img_size=224):
    if train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.RandomResizedCrop(img_size, scale=(0.8,1.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])

def make_dataloaders(data_dir, batch_size=32, img_size=224, num_workers=4):
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")

    train_ds = datasets.ImageFolder(train_dir, transform=get_transforms(train=True, img_size=img_size))
    val_ds = datasets.ImageFolder(val_dir, transform=get_transforms(train=False, img_size=img_size))
    test_ds = datasets.ImageFolder(test_dir, transform=get_transforms(train=False, img_size=img_size))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    class_names = train_ds.classes
    return train_loader, val_loader, test_loader, class_names

def evaluate_model(model, dataloader, device):
    model.eval()
    preds = []
    targets = []
    with torch.no_grad():
        for xb, yb in dataloader:
            xb = xb.to(device)
            out = model(xb)
            p = torch.argmax(out, dim=1).cpu().numpy()
            preds.append(p)
            targets.append(yb.numpy())
    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    acc = accuracy_score(targets, preds)
    prec = precision_score(targets, preds, average='macro', zero_division=0)
    rec = recall_score(targets, preds, average='macro', zero_division=0)
    cm = confusion_matrix(targets, preds)
    return {"accuracy": acc, "precision": prec, "recall": rec, "confusion_matrix": cm}
