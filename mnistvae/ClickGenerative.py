#!/usr/bin/env python3
"""Click a test-set latent mean to decode and display an MNIST image."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from mnistvae.mnist import MNIST
from mnistvae.vae import VAE


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "out" / "p2"
MODEL_PATH = Path(__file__).resolve().parent / "model" / "VAE.pt"


def load_model(device):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained checkpoint not found: {MODEL_PATH}")
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model = VAE(latent_dim=int(checkpoint.get("latent_dim", 2))).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def get_test_latents(model, device):
    dataset = MNIST("test")
    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    means, labels = [], []
    with torch.inference_mode():
        for images, targets in loader:
            latent_mean, _ = model.encode(images.to(device, non_blocking=True))
            means.append(latent_mean.cpu().numpy())
            labels.append(targets.numpy())
    return np.concatenate(means), np.concatenate(labels)


class ClickToGenerate:
    def __init__(self, model, means, labels, device):
        self.model = model
        self.means = means
        self.labels = labels
        self.device = device
        self.fig, (self.latent_ax, self.image_ax) = plt.subplots(
            1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [1.5, 1]}
        )
        scatter = self.latent_ax.scatter(
            means[:, 0], means[:, 1], c=labels, cmap="tab10", vmin=-0.5, vmax=9.5,
            s=5, alpha=0.6, linewidths=0,
        )
        colorbar = self.fig.colorbar(scatter, ax=self.latent_ax, ticks=range(10), fraction=0.046, pad=0.04)
        colorbar.set_label("Digit label")
        self.latent_ax.set_title("MNIST test-set latent means")
        self.latent_ax.set_xlabel("z1")
        self.latent_ax.set_ylabel("z2")
        axes_path = OUTPUT_DIR / "latent_axes.json"
        if axes_path.exists():
            limits = json.loads(axes_path.read_text())
            self.latent_ax.set_xlim(limits[0])
            self.latent_ax.set_ylim(limits[1])
        else:
            self.latent_ax.set_xlim(*self._padded_limits(means[:, 0]))
            self.latent_ax.set_ylim(*self._padded_limits(means[:, 1]))

        self.image_ax.set_title("Click a point to generate")
        self.image_ax.axis("off")
        self.image_artist = self.image_ax.imshow(np.zeros((28, 28)), cmap="gray", vmin=0, vmax=1)
        self.click_marker = self.latent_ax.scatter([], [], marker="x", s=90, c="red", linewidths=2)
        self.status_text = self.latent_ax.text(
            0.02, 0.02, "", transform=self.latent_ax.transAxes,
            ha="left", va="bottom", color="darkred",
        )
        self.last_generated = None
        self.cid = self.fig.canvas.mpl_connect("button_press_event", self.on_click)

    @staticmethod
    def _padded_limits(values):
        low, high = np.quantile(values, [0.005, 0.995])
        pad = max(float(high - low) * 0.08, 0.1)
        return float(low - pad), float(high + pad)

    def on_click(self, event):
        if event.inaxes is not self.latent_ax or event.xdata is None or event.ydata is None:
            return False

        z1, z2 = float(event.xdata), float(event.ydata)
        latent = torch.tensor([[z1, z2]], dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            generated = self.model.decode(latent)[0, 0].cpu().numpy()
        self.last_generated = generated
        self.click_marker.set_offsets(np.array([[z1, z2]]))
        self.image_artist.set_data(generated)
        self.image_ax.set_title(f"Generated at ({z1:.2f}, {z2:.2f})")
        self.status_text.set_text(f"z=({z1:.2f}, {z2:.2f})")
        self.fig.canvas.draw_idle()
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--simulate-click", action="store_true",
        help="simulate one click and exit (useful without a graphical display)",
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    model = load_model(device)
    means, labels = get_test_latents(model, device)
    app = ClickToGenerate(model, means, labels, device)

    if args.simulate_click:
        point = means[len(means) // 2]
        event = SimpleNamespace(inaxes=app.latent_ax, xdata=float(point[0]), ydata=float(point[1]))
        handled = app.on_click(event)
        if not handled or app.last_generated is None or app.last_generated.shape != (28, 28):
            raise RuntimeError("Simulated click did not produce a 28x28 image")
        print(f"Simulated click at ({point[0]:.4f}, {point[1]:.4f}) generated a 28x28 image.")
        return

    plt.show()


if __name__ == "__main__":
    main()
