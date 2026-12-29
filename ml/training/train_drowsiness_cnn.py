"""Train a lightweight PyTorch CNN for eye-state (open/closed) or yawning classification.

Expected ImageFolder layout (e.g. from MRL Eye Dataset):
  ml/datasets/mrl_eye/train/closed/*.png
  ml/datasets/mrl_eye/train/open/*.png
  ml/datasets/mrl_eye/val/closed/*.png
  ml/datasets/mrl_eye/val/open/*.png

Usage:
  python ml/training/train_drowsiness_cnn.py --data-dir ml/datasets/mrl_eye --epochs 25
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train lightweight Eye/Yawn CNN classifier")
    parser.add_argument("--data-dir", type=str, default="ml/datasets/mrl_eye")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--output", type=str, default="ml/weights/drowsiness_eye_cnn.pth")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader
        from torchvision import datasets, transforms
        from sklearn.metrics import classification_report, f1_score
    except ImportError as exc:
        raise SystemExit("Install torch, torchvision, and scikit-learn to train this CNN.") from exc

    data_root = Path(args.data_dir)
    if not (data_root / "train").exists() or not (data_root / "val").exists():
        raise SystemExit(f"Expected train/ and val/ folders under {data_root}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((args.img_size, args.img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((args.img_size, args.img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    train_ds = datasets.ImageFolder(data_root / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_root / "val", transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    class EyeStateCNN(nn.Module):
        def __init__(self, num_classes: int):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 24, 3, padding=1),
                nn.BatchNorm2d(24),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(24, 48, 3, padding=1),
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(48, 96, 3, padding=1),
                nn.BatchNorm2d(96),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(96, num_classes),
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    model = EyeStateCNN(len(train_ds.classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = -1.0
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        scheduler.step()

        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                logits = model(imgs.to(device))
                preds = logits.argmax(dim=1).cpu().tolist()
                y_pred.extend(preds)
                y_true.extend(labels.tolist())

        macro_f1 = f1_score(y_true, y_pred, average="macro")
        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={train_loss / len(train_ds):.4f} | val_macro_f1={macro_f1:.4f}"
        )
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            torch.save({"model_state": model.state_dict(), "classes": train_ds.classes}, out_path)

    print(f"Best macro F1: {best_f1:.4f} -> saved to {out_path}")
    report_path = Path("ml/evaluation/outputs/drowsiness_cnn_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = classification_report(y_true, y_pred, target_names=train_ds.classes, output_dict=True)
    report_path.write_text(json.dumps({"best_macro_f1": best_f1, "report": report}, indent=2))


if __name__ == "__main__":
    main()
