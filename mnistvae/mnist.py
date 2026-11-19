"""Dataset reader for the local MNIST PNG and label files."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class MNIST(Dataset):
    def __init__(self, split="train", transform=None):
        if split not in {"train", "test"}:
            raise ValueError("split must be 'train' or 'test'")

        self.datapath = Path(__file__).resolve().parent / "data"
        self.split = split
        self.transform = transform
        self.image_paths = sorted(
            (self.datapath / split).glob("*.png"), key=lambda path: int(path.stem)
        )
        if not self.image_paths:
            raise FileNotFoundError(f"No {split} PNG files found in {self.datapath / split}")

        label_path = self.datapath / f"{split}_label.txt"
        self.labels = [int(value) for value in label_path.read_text().split()] if label_path.exists() else []

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        with Image.open(self.image_paths[idx]) as source:
            image = source.convert("L")
            if self.transform is not None:
                tensor = self.transform(image)
            else:
                pixels = np.asarray(image, dtype=np.float32) / 255.0
                tensor = torch.from_numpy(pixels).unsqueeze(0)

        if not isinstance(tensor, torch.Tensor):
            tensor = torch.as_tensor(np.asarray(tensor), dtype=torch.float32)
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        if tensor.shape != (1, 28, 28):
            raise ValueError(f"Expected a (1, 28, 28) image, got {tuple(tensor.shape)}")

        # Some starter data bundles include fewer train labels than train images.
        label = self.labels[idx] if idx < len(self.labels) else -1
        return tensor.float(), label
