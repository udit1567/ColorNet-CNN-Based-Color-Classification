"""ColorNet: four convolutional blocks, global average pooling, and a two-layer classifier."""
import torch
from torch import nn
from .config import *

CONV_SPEC = [(3, 16, 5), (16, 32, 3), (32, 64, 3), (64, 64, 3)]   # in, out, kernel
LAYERS = ["conv1", "conv2", "conv3", "conv4"]


class ColorNet(nn.Module):
    def __init__(self, mean=(0.5,) * 3, std=(0.25,) * 3, n_classes=len(CLASSES)):
        super().__init__()
        # Normalisation is part of the model so that checkpoints are self-contained.
        self.register_buffer("mean", torch.as_tensor(mean).float().view(1, 3, 1, 1))
        self.register_buffer("std", torch.as_tensor(std).float().view(1, 3, 1, 1))
        for name, (i, o, k) in zip(LAYERS, CONV_SPEC):
            conv = nn.Conv2d(i, o, k, padding=k // 2, bias=False)
            nn.init.kaiming_normal_(conv.weight, nonlinearity="relu")
            setattr(self, name, conv)
            setattr(self, name.replace("conv", "bn"), nn.BatchNorm2d(o))
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64, 64)
        self.drop = nn.Dropout(DROPOUT)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x, capture=None, edit=None):
        """`capture`: dict filled with post-ReLU activations (pre-pooling).
        `edit`: {layer: fn} applied to that layer's activations (for ablations)."""
        x = (x - self.mean) / self.std
        for i, name in enumerate(LAYERS):
            x = torch.relu(getattr(self, f"bn{i+1}")(getattr(self, name)(x)))
            if edit and name in edit: x = edit[name](x)
            if capture is not None: capture[name] = x
            if i < 3: x = self.pool(x)
        x = x.mean((2, 3))
        x = torch.relu(self.fc1(x))
        if edit and "fc1" in edit: x = edit["fc1"](x)
        if capture is not None: capture["fc1"] = x
        return self.fc2(self.drop(x))


def load_model(path):
    m = ColorNet()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()
