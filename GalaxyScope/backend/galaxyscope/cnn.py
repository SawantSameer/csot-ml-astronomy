"""Week 1-3 model: the GalaxyCNN from the course, plus inference helpers."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

DEFAULT_CLASSES = ["elliptical", "spiral", "spiral_barred"]  # ImageFolder sorts alphabetically
IMG_SIZE = 64

# Identical to the Week-1 pipeline: Resize -> ToTensor -> Normalize(0.5, 0.5).
preprocess = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
    ]
)


class GalaxyCNN(nn.Module):
    """Two Conv-ReLU-Pool blocks and a linear head (Week-3 architecture, unchanged)."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class MorphologyClassifier:
    """Loads `galaxy_model.pth` (+ optional metadata json) and classifies PIL images."""

    def __init__(self, weights_path: Path, meta_path: Path | None = None, device: str = "cpu"):
        self.device = device
        self.meta: dict = {}
        if meta_path and Path(meta_path).exists():
            self.meta = json.loads(Path(meta_path).read_text())
        self.classes: list[str] = self.meta.get("classes", DEFAULT_CLASSES)
        self.model = GalaxyCNN(num_classes=len(self.classes))
        self.loaded = False
        if Path(weights_path).exists():
            state = torch.load(weights_path, map_location=device, weights_only=True)
            self.model.load_state_dict(state)
            self.loaded = True
        self.model.to(device).eval()

    @torch.no_grad()
    def predict(self, image: Image.Image) -> dict:
        if not self.loaded:
            raise RuntimeError("CNN weights not found; run `python -m galaxyscope.train` first.")
        x = preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[0].cpu().tolist()
        ranked = sorted(zip(self.classes, probs), key=lambda kv: -kv[1])
        return {
            "label": ranked[0][0],
            "confidence": round(ranked[0][1], 4),
            "probabilities": {c: round(p, 4) for c, p in zip(self.classes, probs)},
        }
