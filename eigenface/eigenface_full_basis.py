#!/usr/bin/env python3
"""Eigenface reconstruction retaining numerical and exact null components."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from eigenface import COMPONENT_COUNTS, SEED, load_images


HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE.parent / "out" / "p1_full_basis"
TEST_IMAGE_NAME = "subject15.normal"


def full_svd_basis(
    matrix: np.ndarray, covariance_denominator: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return all D right singular vectors, padding eigenvalues with zeros."""
    _, singular_values, right_vectors = np.linalg.svd(matrix, full_matrices=True)
    eigenvalues = np.zeros(right_vectors.shape[0], dtype=np.float64)
    eigenvalues[: singular_values.size] = singular_values**2 / covariance_denominator

    for vector in right_vectors:
        pivot = int(np.argmax(np.abs(vector)))
        if vector[pivot] < 0:
            vector *= -1

    if singular_values.size:
        tolerance = max(matrix.shape) * np.finfo(np.float64).eps * singular_values[0]
        numerical_rank = int(np.count_nonzero(singular_values > tolerance))
    else:
        numerical_rank = 0
    return eigenvalues, right_vectors, numerical_rank


def render(vector: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    low, high = float(vector.min()), float(vector.max())
    if low == high:
        scaled = np.zeros_like(vector)
    else:
        scaled = (vector - low) / (high - low) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8).reshape(image_size[1], image_size[0])


def save_components(
    vectors: np.ndarray,
    eigenvalues: np.ndarray,
    image_size: tuple[int, int],
    method: str,
) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    for index, axis in enumerate(axes.flat):
        axis.axis("off")
        if index >= vectors.shape[0]:
            continue
        image = render(vectors[index], image_size)
        Image.fromarray(image, mode="L").save(
            OUTPUT_DIR / f"eigenface_{method}_{index + 1}.png"
        )
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(f"PC {index + 1}\nλ={eigenvalues[index]:.3g}", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"eigenfaces_{method}_grid.png", dpi=180)
    plt.close(fig)


def reconstruct(
    image: np.ndarray, mean: np.ndarray, vectors: np.ndarray, count: int, centered: bool
) -> np.ndarray:
    basis = vectors[: min(count, vectors.shape[0])]
    residual = image - mean if centered else image
    projection = (residual @ basis.T) @ basis
    return mean + projection if centered else projection


def save_reconstruction_figure(
    original: np.ndarray,
    estimates: dict[int, np.ndarray],
    image_size: tuple[int, int],
    method: str,
) -> None:
    fig, axes = plt.subplots(1, len(COMPONENT_COUNTS) + 1, figsize=(15, 3.2))
    axes[0].imshow(
        original.reshape(image_size[1], image_size[0]), cmap="gray", vmin=0, vmax=255
    )
    axes[0].set_title("Original")
    axes[0].axis("off")
    for axis, count in zip(axes[1:], COMPONENT_COUNTS):
        image = np.clip(np.rint(estimates[count]), 0, 255).astype(np.uint8)
        axis.imshow(
            image.reshape(image_size[1], image_size[0]), cmap="gray", vmin=0, vmax=255
        )
        axis.set_title(f"M={count}")
        axis.axis("off")
    fig.suptitle(f"{method.capitalize()} reconstruction (full basis)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"reconstructions_{method}.png", dpi=180)
    plt.close(fig)


def main() -> None:
    np.random.seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_paths, samples, image_size = load_images(HERE / "facial_data" / "train")
    test_paths, test_samples, test_size = load_images(HERE / "facial_data" / "test")
    if test_size != image_size:
        raise ValueError(f"Train size {image_size} differs from test size {test_size}")

    matching = [index for index, path in enumerate(test_paths) if path.name == TEST_IMAGE_NAME]
    if not matching:
        raise FileNotFoundError(f"Selected test image {TEST_IMAGE_NAME!r} was not found")
    original = test_samples[matching[0]]
    Image.fromarray(
        original.reshape(image_size[1], image_size[0]).astype(np.uint8), mode="L"
    ).save(OUTPUT_DIR / f"original_test_{TEST_IMAGE_NAME}.png")

    mean_face = samples.mean(axis=0)
    estimates: dict[str, dict[int, np.ndarray]] = {}
    errors: dict[str, dict[int, float]] = {}
    numerical_ranks: dict[str, int] = {}
    basis_sizes: dict[str, int] = {}
    leading_eigenvalues: dict[str, np.ndarray] = {}
    for method, matrix, mean, centered, denominator in (
        ("centered", samples - mean_face, mean_face, True, len(train_paths) - 1),
        ("uncentered", samples, np.zeros_like(mean_face), False, len(train_paths)),
    ):
        values, vectors, numerical_rank = full_svd_basis(matrix, denominator)
        numerical_ranks[method] = numerical_rank
        basis_sizes[method] = int(vectors.shape[0])
        leading_eigenvalues[method] = values[:10].copy()
        estimates[method] = {}
        errors[method] = {}
        for count in COMPONENT_COUNTS:
            estimate = reconstruct(original, mean, vectors, count, centered)
            estimates[method][count] = estimate
            errors[method][count] = float(np.mean((original - estimate) ** 2))
            rendered = np.clip(np.rint(estimate), 0, 255).astype(np.uint8)
            Image.fromarray(
                rendered.reshape(image_size[1], image_size[0]), mode="L"
            ).save(OUTPUT_DIR / f"recon_{method}_M{count}.png")
        save_reconstruction_figure(original, estimates[method], image_size, method)
        save_components(vectors, values, image_size, method)
        del values, vectors

    with (OUTPUT_DIR / "mse.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("M", "centered_mse", "uncentered_mse", "centered_components_used", "uncentered_components_used"))
        for count in COMPONENT_COUNTS:
            writer.writerow(
                (
                    count,
                    f"{errors['centered'][count]:.12g}",
                    f"{errors['uncentered'][count]:.12g}",
                    min(count, basis_sizes["centered"]),
                    min(count, basis_sizes["uncentered"]),
                )
            )

    with (OUTPUT_DIR / "eigenvalues.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("component", "centered_eigenvalue", "uncentered_eigenvalue"))
        for index in range(10):
            writer.writerow(
                (
                    index + 1,
                    f"{leading_eigenvalues['centered'][index]:.12g}",
                    f"{leading_eigenvalues['uncentered'][index]:.12g}",
                )
            )

    metadata = {
        "training_images": len(train_paths),
        "test_images": len(test_paths),
        "selected_test_image": TEST_IMAGE_NAME,
        "image_width": image_size[0],
        "image_height": image_size[1],
        "pixels_per_image": int(samples.shape[1]),
        "centered_numerical_rank": numerical_ranks["centered"],
        "uncentered_numerical_rank": numerical_ranks["uncentered"],
        "centered_basis_components": basis_sizes["centered"],
        "uncentered_basis_components": basis_sizes["uncentered"],
        "basis_description": (
            "All D right singular vectors are retained; eigenvalues beyond "
            "min(N, D) are zero. Numerical-rank truncation is not applied."
        ),
        "mse": {
            method: {str(count): error for count, error in method_errors.items()}
            for method, method_errors in errors.items()
        },
        "seed": SEED,
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")

    lines = [
        "CS520 Homework 3 Problem 1: full-basis eigenface results",
        f"Training images N: {len(train_paths)}",
        f"Image size: {image_size[0]} x {image_size[1]} pixels (D={samples.shape[1]})",
        f"Selected test image: {TEST_IMAGE_NAME}",
        f"Numerical rank: centered={numerical_ranks['centered']}; uncentered={numerical_ranks['uncentered']}",
        f"Full basis size: centered={basis_sizes['centered']}; uncentered={basis_sizes['uncentered']}",
        "Every right singular vector is retained, including numerical near-null and exact null directions.",
        "M, centered MSE, uncentered MSE, centered used, uncentered used",
    ]
    for count in COMPONENT_COUNTS:
        lines.append(
            f"{count}, {errors['centered'][count]:.8f}, {errors['uncentered'][count]:.8f}, "
            f"{min(count, basis_sizes['centered'])}, {min(count, basis_sizes['uncentered'])}"
        )
    lines.append(
        "M=1000 and M=4000 include different numbers of arbitrary null-space directions, "
        "so their full-basis projections can differ."
    )
    (OUTPUT_DIR / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
