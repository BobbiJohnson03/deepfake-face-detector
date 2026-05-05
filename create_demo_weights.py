"""
Create a placeholder `fake_detector.pt` so the Flask app has something to load
before you train your real model.

This writes out a ResNet50 with ImageNet pre-trained backbone + a fresh (random)
2-class head. Predictions will be essentially random, but the app will run
without errors so you can verify the UI end-to-end.

Usage:
    python create_demo_weights.py

Delete the resulting file (or overwrite it) once you train a real model via
`python model_train.py`.
"""
import torch
import torch.nn as nn
from torchvision import models


def main():
    print("[info] Building ResNet50 with ImageNet weights...")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, 2)

    torch.save({
        "state_dict": model.state_dict(),
        "class_names": ["fake", "real"],
        "val_acc": 0.0,
        "note": "DEMO WEIGHTS — predictions are random. Train with "
                "`python model_train.py` to get a real model.",
    }, "fake_detector.pt")
    print("[done] Saved demo weights to fake_detector.pt")


if __name__ == "__main__":
    main()
