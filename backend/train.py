"""
Optional training script: Fine-tune MobileNetV2 classification head.
Use when you have 50+ images per defect category for better accuracy.

Usage:
    cd backend
    python train.py
"""
import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models
from datetime import datetime

from config import (
    DATA_DIR, MODELS_DIR, IMAGE_SIZE,
    BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS, TRAIN_SPLIT
)
from preprocess import get_training_transforms, get_validation_transforms


def train_model():
    """Fine-tune MobileNetV2 on the collected dataset."""

    print("=" * 60)
    print("  Defect Detection — Fine-Tuning Training Script")
    print("=" * 60)

    # Check for data
    if not os.path.exists(DATA_DIR):
        print("[✗] Data directory not found:", DATA_DIR)
        return

    # Load dataset using ImageFolder (each subfolder = one class)
    train_transforms = get_training_transforms()
    val_transforms = get_validation_transforms()

    full_dataset = datasets.ImageFolder(DATA_DIR, transform=train_transforms)

    if len(full_dataset) == 0:
        print("[✗] No images found in", DATA_DIR)
        return

    class_names = full_dataset.classes
    num_classes = len(class_names)

    print(f"\n[i] Found {len(full_dataset)} images in {num_classes} classes:")
    for i, name in enumerate(class_names):
        count = sum(1 for _, label in full_dataset.samples if label == i)
        print(f"    {name}: {count} images")

    # Split into train/val
    train_size = int(len(full_dataset) * TRAIN_SPLIT)
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # Override val transforms (no augmentation)
    val_dataset.dataset = datasets.ImageFolder(DATA_DIR, transform=val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"\n[i] Train: {train_size} | Val: {val_size}")

    # Load MobileNetV2
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

    # Freeze feature extractor layers
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace classifier head
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(1280, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes),
    )

    device = torch.device("cpu")
    model.to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # Training loop
    print(f"\n[→] Starting training for {NUM_EPOCHS} epochs...")
    best_val_acc = 0.0

    for epoch in range(NUM_EPOCHS):
        # Train phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            train_correct += (predicted == labels).sum().item()
            train_total += labels.size(0)

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)

        train_acc = 100 * train_correct / max(train_total, 1)
        val_acc = 100 * val_correct / max(val_total, 1)

        print(f"  Epoch {epoch+1}/{NUM_EPOCHS} "
              f"| Train Loss: {train_loss/max(train_total,1):.4f} "
              f"| Train Acc: {train_acc:.1f}% "
              f"| Val Acc: {val_acc:.1f}%")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(MODELS_DIR, "best_model.pth")
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "num_classes": num_classes,
                "val_accuracy": val_acc,
                "epoch": epoch + 1,
            }, save_path)
            print(f"  [✓] Best model saved (Val Acc: {val_acc:.1f}%)")

        scheduler.step()

    # Save final training info
    info = {
        "class_names": class_names,
        "num_classes": num_classes,
        "best_val_accuracy": best_val_acc,
        "total_images": len(full_dataset),
        "trained_at": datetime.now().isoformat(),
    }
    with open(os.path.join(MODELS_DIR, "training_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print(f"\n[✓] Training complete! Best validation accuracy: {best_val_acc:.1f}%")
    print(f"    Model saved to: {os.path.join(MODELS_DIR, 'best_model.pth')}")


if __name__ == "__main__":
    train_model()
