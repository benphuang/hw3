#!/usr/bin/env python3
"""Train the homework VAE and write its report artifacts."""

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mnistvae.mnist import MNIST
from mnistvae.vae import VAE


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "out" / "p2"
MODEL_PATH = Path(__file__).resolve().parent / "model" / "VAE.pt"
SEED = 534
LATENT_DIM = 2
MAX_EPOCHS = 50
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
BETA = 1.0
MIN_EPOCHS = 10
PATIENCE = 6
MIN_DELTA = 0.05
NUM_WORKERS = 4


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader(dataset, batch_size, shuffle, device, generator=None):
    options = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": NUM_WORKERS,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
        "generator": generator,
    }
    if NUM_WORKERS > 0:
        options["persistent_workers"] = True
    return DataLoader(**options)


def loss_terms(reconstruction, images, mean, logvar):
    reconstruction_loss = F.binary_cross_entropy(reconstruction, images, reduction="sum")
    kl_loss = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp())
    return reconstruction_loss, kl_loss


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = np.zeros(3, dtype=np.float64)
    count = 0

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)

            reconstruction, mean, logvar = model(images)
            reconstruction_loss, kl_loss = loss_terms(reconstruction, images, mean, logvar)
            total_loss = reconstruction_loss + BETA * kl_loss

            if training:
                total_loss.backward()
                optimizer.step()

            batch_count = images.shape[0]
            totals += np.array([
                total_loss.detach().item(),
                reconstruction_loss.detach().item(),
                kl_loss.detach().item(),
            ])
            count += batch_count

    return (totals / count).tolist()


def write_architecture(model):
    module_rows = [
        ("Encoder", "Conv2d", "1→32", "4×4", "2", "1", "14×14", 1 * 32 * 4 * 4 + 32),
        ("Encoder", "LeakyReLU", "32", "—", "—", "—", "14×14", 0),
        ("Encoder", "Conv2d", "32→64", "4×4", "2", "1", "7×7", 32 * 64 * 4 * 4 + 64),
        ("Encoder", "LeakyReLU", "64", "—", "—", "—", "7×7", 0),
        ("Encoder", "Conv2d", "64→128", "3×3", "1", "1", "7×7", 64 * 128 * 3 * 3 + 128),
        ("Encoder", "LeakyReLU", "128", "—", "—", "—", "7×7", 0),
        ("Encoder heads ×2", "Conv2d", "128→2", "7×7", "1", "0", "1×1", 128 * 2 * 7 * 7 + 2),
        ("Decoder", "ConvTranspose2d", "2→128", "7×7", "1", "0", "7×7", 2 * 128 * 7 * 7 + 128),
        ("Decoder", "LeakyReLU", "128", "—", "—", "—", "7×7", 0),
        ("Decoder", "ConvTranspose2d", "128→64", "4×4", "2", "1", "14×14", 128 * 64 * 4 * 4 + 64),
        ("Decoder", "LeakyReLU", "64", "—", "—", "—", "14×14", 0),
        ("Decoder", "ConvTranspose2d", "64→32", "4×4", "2", "1", "28×28", 64 * 32 * 4 * 4 + 32),
        ("Decoder", "LeakyReLU", "32", "—", "—", "—", "28×28", 0),
        ("Decoder", "Conv2d", "32→1", "3×3", "1", "1", "28×28", 32 * 1 * 3 * 3 + 1),
        ("Decoder", "Sigmoid", "1", "—", "—", "—", "28×28", 0),
    ]
    lines = [
        "VAE layer summary (input images are B×1×28×28; latent dimension is 2)",
        "Convolutional encoder has no Linear layers. Mean and log-variance heads are separate and unactivated.",
        "The two encoder heads each have 12,546 parameters.",
        "Decoder Sigmoid returns Bernoulli pixel means in [0, 1].",
        "",
        "| Part | Layer | Channels | Kernel | Stride | Padding | Output spatial size | Parameters |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in module_rows:
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.extend((
        "",
        f"Total trainable parameters: {sum(p.numel() for p in model.parameters()):,}",
        "Parameter counts include biases. Both mean and log-variance heads are counted.",
    ))
    (OUTPUT_DIR / "architecture.txt").write_text("\n".join(lines) + "\n")

    # A compact shape diagram to make the layer progression easy to redraw.
    fig, axis = plt.subplots(figsize=(12, 3.2))
    axis.axis("off")
    boxes = [
        (0.02, "Input\n1×28×28"),
        (0.18, "Conv 1→32\n14×14"),
        (0.34, "Conv 32→64\n7×7"),
        (0.50, "Conv 64→128\n7×7"),
        (0.66, "μ, log σ²\n2 values each"),
        (0.82, "ConvTranspose\n2→128→64→32"),
        (0.96, "Output\n1×28×28"),
    ]
    for index, (x, label) in enumerate(boxes):
        axis.text(x, 0.52, label, ha="center", va="center", fontsize=9,
                  bbox={"boxstyle": "round,pad=0.45", "facecolor": "#eef4ff", "edgecolor": "#5577aa"},
                  transform=axis.transAxes)
        if index < len(boxes) - 1:
            next_x = boxes[index + 1][0]
            axis.annotate("", xy=(next_x - 0.055, 0.52), xytext=(x + 0.055, 0.52),
                          xycoords=axis.transAxes, textcoords=axis.transAxes,
                          arrowprops={"arrowstyle": "->", "color": "#555"})
    axis.set_title("Convolutional 2-D VAE", pad=10)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "architecture.png", dpi=180)
    plt.close(fig)


def encode_test_set(model, loader, device):
    model.eval()
    all_means, all_labels = [], []
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            means, _ = model.encode(images)
            all_means.append(means.cpu().numpy())
            all_labels.append(labels.numpy())
    return np.concatenate(all_means), np.concatenate(all_labels)


def coordinate_name(value):
    return f"{value:+.3f}".replace("+", "p").replace("-", "m").replace(".", "p")


def save_click_examples(model, means, labels, device):
    examples_dir = OUTPUT_DIR / "click_examples"
    examples_dir.mkdir(parents=True, exist_ok=True)
    class_centers = {
        digit: means[labels == digit].mean(axis=0)
        for digit in (0, 1, 7)
    }
    chosen = []
    for digit, center in class_centers.items():
        indices = np.flatnonzero(labels == digit)
        chosen_index = indices[np.argmin(np.sum((means[indices] - center) ** 2, axis=1))]
        chosen.append((f"digit{digit}", means[chosen_index]))
    chosen.append(("between_0_1", (class_centers[0] + class_centers[1]) / 2))

    rows = []
    model.eval()
    with torch.inference_mode():
        for label, point in chosen:
            latent = torch.as_tensor(point, dtype=torch.float32, device=device).unsqueeze(0)
            image = model.decode(latent)[0, 0].cpu().numpy()
            x, y = map(float, point)
            filename = f"{label}_z1_{coordinate_name(x)}_z2_{coordinate_name(y)}.png"
            plt.imsave(examples_dir / filename, image, cmap="gray", vmin=0, vmax=1)
            rows.append((label, x, y, filename))
    with (examples_dir / "coordinates.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("selection", "z1", "z2", "file"))
        writer.writerows(rows)
    return rows


def save_latent_outputs(model, test_loader, device):
    means, labels = encode_test_set(model, test_loader, device)
    np.save(OUTPUT_DIR / "latent_means.npy", means)
    np.save(OUTPUT_DIR / "latent_labels.npy", labels)

    x_low, x_high = np.quantile(means[:, 0], [0.005, 0.995])
    y_low, y_high = np.quantile(means[:, 1], [0.005, 0.995])
    x_padding = max((x_high - x_low) * 0.08, 0.1)
    y_padding = max((y_high - y_low) * 0.08, 0.1)
    axes_limits = [
        [float(x_low - x_padding), float(x_high + x_padding)],
        [float(y_low - y_padding), float(y_high + y_padding)],
    ]
    (OUTPUT_DIR / "latent_axes.json").write_text(json.dumps(axes_limits) + "\n")

    fig, axis = plt.subplots(figsize=(8, 6.5))
    points = axis.scatter(means[:, 0], means[:, 1], c=labels, cmap="tab10", vmin=-0.5, vmax=9.5,
                          s=5, alpha=0.6, linewidths=0)
    colorbar = fig.colorbar(points, ax=axis, ticks=range(10))
    colorbar.set_label("Digit label")
    axis.set(xlim=axes_limits[0], ylim=axes_limits[1], xlabel="z1", ylabel="z2",
             title="MNIST test-set latent means")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "latent_scatter.png", dpi=180)
    plt.close(fig)

    coordinate_rows = save_click_examples(model, means, labels, device)
    coordinates = {
        "count": int(len(means)),
        "z1_min": float(means[:, 0].min()), "z1_max": float(means[:, 0].max()),
        "z2_min": float(means[:, 1].min()), "z2_max": float(means[:, 1].max()),
        "z1_0.5_99.5_percentile": [float(x_low), float(x_high)],
        "z2_0.5_99.5_percentile": [float(y_low), float(y_high)],
        "axes_limits": axes_limits,
        "label_means": {
            str(digit): means[labels == digit].mean(axis=0).tolist()
            for digit in range(10)
        },
    }
    (OUTPUT_DIR / "latent_summary.json").write_text(json.dumps(coordinates, indent=2) + "\n")
    return means, labels, coordinates, coordinate_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")

    seed_everything(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Python/PyTorch device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    train_dataset = MNIST("train")
    test_dataset = MNIST("test")
    train_generator = torch.Generator().manual_seed(SEED)
    train_loader = make_loader(train_dataset, args.batch_size, True, device, train_generator)
    test_loader = make_loader(test_dataset, args.batch_size, False, device)
    print(f"Dataset sizes: train={len(train_dataset)}, test={len(test_dataset)}")
    print(f"Train labels available: {len(train_dataset.labels)}; missing labels are ignored by training.")

    model = VAE(latent_dim=LATENT_DIM).to(device)
    write_architecture(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    log_path = OUTPUT_DIR / "training_log.csv"
    best_test = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    log_rows = []

    for epoch in range(1, args.epochs + 1):
        train_total, train_recon, train_kl = run_epoch(model, train_loader, device, optimizer)
        test_total, test_recon, test_kl = run_epoch(model, test_loader, device)
        row = {
            "epoch": epoch,
            "train_total": train_total, "train_reconstruction": train_recon, "train_kl": train_kl,
            "test_total": test_total, "test_reconstruction": test_recon, "test_kl": test_kl,
        }
        log_rows.append(row)
        with log_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerows(log_rows)

        print(
            f"epoch {epoch:02d}/{args.epochs}: train={train_total:.3f} "
            f"(recon {train_recon:.3f}, KL {train_kl:.3f}); "
            f"test={test_total:.3f} (recon {test_recon:.3f}, KL {test_kl:.3f})",
            flush=True,
        )

        if test_total < best_test - MIN_DELTA:
            best_test = test_total
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch >= MIN_EPOCHS and epochs_without_improvement >= PATIENCE:
            print(f"Early stopping at epoch {epoch}: test loss did not improve by {MIN_DELTA} for {PATIENCE} epochs.")
            break

    if best_state is None:
        raise RuntimeError("Training ended without a finite checkpoint")
    model.load_state_dict(best_state)
    best_row = log_rows[best_epoch - 1]
    checkpoint = {
        "state_dict": model.state_dict(),
        "latent_dim": LATENT_DIM,
        "best_epoch": best_epoch,
        "best_test_total": best_row["test_total"],
        "config": {
            "seed": SEED, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "beta": BETA, "max_epochs": args.epochs, "optimizer": "Adam",
            "early_stopping": {"min_epochs": MIN_EPOCHS, "patience": PATIENCE, "min_delta": MIN_DELTA},
        },
    }
    torch.save(checkpoint, MODEL_PATH)

    # Re-evaluate the saved best checkpoint with a fixed RNG seed so its reported
    # validation loss can be reproduced exactly after loading the checkpoint.
    fixed_eval_seed = SEED + 1
    loaded_checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(loaded_checkpoint["state_dict"])

    def fixed_seed_test_metrics():
        torch.manual_seed(fixed_eval_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(fixed_eval_seed)
        return run_epoch(model, test_loader, device)

    reproducible_test = fixed_seed_test_metrics()
    repeated_test = fixed_seed_test_metrics()
    reproducibility_difference = float(np.max(np.abs(np.asarray(reproducible_test) - repeated_test)))
    checkpoint["fixed_seed_test_metrics"] = {
        "total": reproducible_test[0],
        "reconstruction": reproducible_test[1],
        "kl": reproducible_test[2],
    }
    checkpoint["fixed_validation_seed"] = fixed_eval_seed
    checkpoint["validation_repeat_max_abs_difference"] = reproducibility_difference
    torch.save(checkpoint, MODEL_PATH)

    epochs = [row["epoch"] for row in log_rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, [row["train_total"] for row in log_rows], label="Train")
    axes[0].plot(epochs, [row["test_total"] for row in log_rows], label="Test")
    axes[0].set(title="Negative ELBO per image", xlabel="Epoch", ylabel="Loss (nats)")
    axes[0].legend()
    axes[1].plot(epochs, [row["train_reconstruction"] for row in log_rows], label="Train reconstruction")
    axes[1].plot(epochs, [row["train_kl"] for row in log_rows], label="Train KL")
    axes[1].plot(epochs, [row["test_reconstruction"] for row in log_rows], label="Test reconstruction")
    axes[1].plot(epochs, [row["test_kl"] for row in log_rows], label="Test KL")
    axes[1].set(title="Loss terms per image", xlabel="Epoch", ylabel="Loss (nats)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "loss_curves.png", dpi=180)
    plt.close(fig)

    means, labels, latent_summary, click_rows = save_latent_outputs(model, test_loader, device)
    run_summary = {
        "python": __import__("sys").version.split()[0],
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "seed": SEED,
        "train_images": len(train_dataset), "test_images": len(test_dataset),
        "train_labels_available": len(train_dataset.labels),
        "epochs_completed": len(log_rows), "best_epoch": best_epoch,
        "best_epoch_metrics": best_row,
        "fixed_validation_seed": fixed_eval_seed,
        "fixed_seed_checkpoint_test_metrics": {
            "total": reproducible_test[0],
            "reconstruction": reproducible_test[1],
            "kl": reproducible_test[2],
        },
        "validation_repeat_max_abs_difference": reproducibility_difference,
        "convergence_criterion": f"stop after epoch {MIN_EPOCHS} when test ELBO improves by less than {MIN_DELTA:.2f} nats/image for {PATIENCE} consecutive epochs, or at max epochs",
        "latent_summary": latent_summary,
        "click_examples": [
            {"selection": label, "z1": x, "z2": y, "file": name}
            for label, x, y, name in click_rows
        ],
        "checkpoint": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
    }
    (OUTPUT_DIR / "training_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n")
    print(f"Best checkpoint: epoch {best_epoch}, test ELBO {best_row['test_total']:.3f} nats/image")
    print(f"Artifacts: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
