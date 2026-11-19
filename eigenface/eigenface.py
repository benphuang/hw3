#!/usr/bin/env python3
"""Centered and uncentered eigenface analysis for CS520 Homework 3."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
TRAIN_DIR = HERE / "facial_data" / "train"
TEST_DIR = HERE / "facial_data" / "test"
OUTPUT_DIR = HERE.parent / "out" / "p1"
COMPONENT_COUNTS = (2, 10, 100, 1000, 4000)
SEED = 0


def load_images(folder: Path) -> tuple[list[Path], np.ndarray, tuple[int, int]]:
    """Load each file as grayscale and return paths and an (N, D) float64 array."""
    paths = sorted(path for path in folder.iterdir() if path.is_file())
    if not paths:
        raise FileNotFoundError(f"No images found in {folder}")

    images = []
    image_size = None
    for path in paths:
        with Image.open(path) as image:
            grayscale = image.convert("L")
            if image_size is None:
                image_size = grayscale.size
            elif grayscale.size != image_size:
                raise ValueError(
                    f"Image {path} has size {grayscale.size}; expected {image_size}"
                )
            images.append(np.asarray(grayscale, dtype=np.float64).reshape(-1))
    return paths, np.stack(images, axis=0), image_size


def deterministic_svd(
    matrix: np.ndarray, covariance_denominator: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return eigenvalues/vectors for matrix.T @ matrix / denominator."""
    _, singular_values, right_vectors = np.linalg.svd(matrix, full_matrices=False)
    eigenvalues = singular_values**2 / covariance_denominator

    # Fix each vector's otherwise arbitrary sign by making its largest entry positive.
    for row in right_vectors:
        pivot = int(np.argmax(np.abs(row)))
        if row[pivot] < 0:
            row *= -1

    if singular_values.size:
        tolerance = max(matrix.shape) * np.finfo(np.float64).eps * singular_values[0]
        rank = int(np.count_nonzero(singular_values > tolerance))
    else:
        rank = 0
    return eigenvalues, right_vectors, rank


def vector_to_image(vector: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """Scale a component to 8-bit grayscale using per-image min-max scaling."""
    low = float(vector.min())
    high = float(vector.max())
    if high == low:
        scaled = np.zeros_like(vector)
    else:
        scaled = (vector - low) / (high - low) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8).reshape(image_size[1], image_size[0])


def save_component_images(
    vectors: np.ndarray,
    eigenvalues: np.ndarray,
    image_size: tuple[int, int],
    prefix: str,
) -> None:
    count = min(10, vectors.shape[0])
    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    for index in range(10):
        axis = axes.flat[index]
        axis.axis("off")
        if index >= count:
            continue
        image = vector_to_image(vectors[index], image_size)
        Image.fromarray(image, mode="L").save(
            OUTPUT_DIR / f"eigenface_{prefix}_{index + 1}.png"
        )
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(f"PC {index + 1}\nλ={eigenvalues[index]:.3g}", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"eigenfaces_{prefix}_grid.png", dpi=180)
    plt.close(fig)


def reconstruct(
    test_vector: np.ndarray,
    mean: np.ndarray,
    vectors: np.ndarray,
    component_count: int,
    centered: bool,
) -> np.ndarray:
    available = min(component_count, vectors.shape[0])
    basis = vectors[:available]
    if centered:
        residual = test_vector - mean
        return mean + (residual @ basis.T) @ basis
    return (test_vector @ basis.T) @ basis


def save_reconstruction_figure(
    original: np.ndarray,
    images: dict[int, np.ndarray],
    image_size: tuple[int, int],
    method: str,
) -> None:
    fig, axes = plt.subplots(1, len(COMPONENT_COUNTS) + 1, figsize=(15, 3.2))
    axes[0].imshow(original.reshape(image_size[1], image_size[0]), cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original")
    axes[0].axis("off")
    for axis, count in zip(axes[1:], COMPONENT_COUNTS):
        rendered = np.clip(np.rint(images[count]), 0, 255).astype(np.uint8)
        axis.imshow(rendered.reshape(image_size[1], image_size[0]), cmap="gray", vmin=0, vmax=255)
        axis.set_title(f"M={count}")
        axis.axis("off")
    fig.suptitle(f"{method.capitalize()} reconstruction")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"reconstructions_{method}.png", dpi=180)
    plt.close(fig)


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(left @ right / denominator) if denominator else float("nan")


def first_matching_component_count(
    errors: list[float], target_error: float, tolerance: float = 1e-12
) -> int | None:
    threshold = target_error + tolerance * max(1.0, abs(target_error))
    for count, error in enumerate(errors, start=1):
        if error <= threshold:
            return count
    return None


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_paths, samples, image_size = load_images(TRAIN_DIR)
    test_paths, test_samples, test_size = load_images(TEST_DIR)
    if test_size != image_size:
        raise ValueError(f"Train size {image_size} differs from test size {test_size}")

    mean_face = samples.mean(axis=0)
    centered_samples = samples - mean_face
    centered_values, centered_vectors_all, centered_rank = deterministic_svd(
        centered_samples, len(train_paths) - 1
    )
    uncentered_values, uncentered_vectors_all, uncentered_rank = deterministic_svd(
        samples, len(train_paths)
    )
    centered_vectors = centered_vectors_all[:centered_rank]
    uncentered_vectors = uncentered_vectors_all[:uncentered_rank]

    # The normal-expression test image is a clear, frontal, neutral face.
    test_name = "subject15.normal"
    matching_tests = [i for i, path in enumerate(test_paths) if path.name == test_name]
    if not matching_tests:
        raise FileNotFoundError(f"Selected test image {test_name!r} was not found in {TEST_DIR}")
    original = test_samples[matching_tests[0]]
    Image.fromarray(original.reshape(image_size[1], image_size[0]).astype(np.uint8), mode="L").save(
        OUTPUT_DIR / f"original_test_{test_name}.png"
    )

    reconstructions: dict[str, dict[int, np.ndarray]] = {"centered": {}, "uncentered": {}}
    errors: dict[str, dict[int, float]] = {"centered": {}, "uncentered": {}}
    for method, basis, mean, use_centering in (
        ("centered", centered_vectors, mean_face, True),
        ("uncentered", uncentered_vectors, np.zeros_like(mean_face), False),
    ):
        for requested_count in COMPONENT_COUNTS:
            estimate = reconstruct(original, mean, basis, requested_count, use_centering)
            reconstructions[method][requested_count] = estimate
            errors[method][requested_count] = float(np.mean((original - estimate) ** 2))
            rendered = np.clip(np.rint(estimate), 0, 255).astype(np.uint8)
            Image.fromarray(rendered.reshape(image_size[1], image_size[0]), mode="L").save(
                OUTPUT_DIR / f"recon_{method}_M{requested_count}.png"
            )
        save_reconstruction_figure(original, reconstructions[method], image_size, method)

    save_component_images(centered_vectors, centered_values[:centered_rank], image_size, "centered")
    save_component_images(uncentered_vectors, uncentered_values[:uncentered_rank], image_size, "uncentered")

    with (OUTPUT_DIR / "mse.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("M", "centered_mse", "uncentered_mse", "centered_components_used", "uncentered_components_used"))
        for count in COMPONENT_COUNTS:
            writer.writerow((
                count,
                f"{errors['centered'][count]:.12g}",
                f"{errors['uncentered'][count]:.12g}",
                min(count, centered_rank),
                min(count, uncentered_rank),
            ))

    with (OUTPUT_DIR / "eigenvalues.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("component", "centered_eigenvalue", "uncentered_eigenvalue"))
        for index in range(10):
            writer.writerow((index + 1, f"{centered_values[index]:.12g}", f"{uncentered_values[index]:.12g}"))

    similarity_rows = []
    for index in range(1, 10):
        similarity_rows.append((
            index,
            index + 1,
            cosine_similarity(uncentered_vectors[index], centered_vectors[index - 1]),
        ))
    with (OUTPUT_DIR / "eigenvector_similarities.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("centered_component_k", "uncentered_component_k_plus_1", "cosine_similarity"))
        writer.writerows((k, kp1, f"{score:.12g}") for k, kp1, score in similarity_rows)

    min_uncentered_for_centered_10 = first_matching_component_count(
        [float(np.mean((original - reconstruct(original, np.zeros_like(mean_face), uncentered_vectors, m, False)) ** 2))
         for m in range(1, uncentered_rank + 1)],
        errors["centered"][10],
    )
    min_uncentered_for_centered_100 = first_matching_component_count(
        [float(np.mean((original - reconstruct(original, np.zeros_like(mean_face), uncentered_vectors, m, False)) ** 2))
         for m in range(1, uncentered_rank + 1)],
        errors["centered"][100],
    )

    metadata = {
        "training_images": len(train_paths),
        "test_images": len(test_paths),
        "selected_test_image": test_name,
        "selected_test_reason": "clear frontal face with neutral expression",
        "image_width": image_size[0],
        "image_height": image_size[1],
        "pixels_per_image": int(samples.shape[1]),
        "dtype": str(samples.dtype),
        "centered_numerical_rank": centered_rank,
        "uncentered_numerical_rank": uncentered_rank,
        "rank_tolerance": "max(matrix.shape) * float64_epsilon * largest_singular_value",
        "centered_first_10_eigenvalues": centered_values[:10].tolist(),
        "uncentered_first_10_eigenvalues": uncentered_values[:10].tolist(),
        "cosine_uncentered_pc1_mean_face": cosine_similarity(uncentered_vectors[0], mean_face),
        "minimum_uncentered_M_matching_centered_M10_mse": min_uncentered_for_centered_10,
        "minimum_uncentered_M_matching_centered_M100_mse": min_uncentered_for_centered_100,
        "mse": {
            method: {str(count): error for count, error in method_errors.items()}
            for method, method_errors in errors.items()
        },
        "seed": SEED,
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")

    lines = [
        "CS520 Homework 3 Problem 1: Eigenface results",
        f"Training images N: {len(train_paths)}",
        f"Test images: {len(test_paths)}",
        f"Image size: {image_size[0]} x {image_size[1]} pixels (D={samples.shape[1]})",
        f"Input dtype: {samples.dtype}",
        f"Selected test image: {test_name} (clear frontal face with neutral expression)",
        f"Numerical rank: centered={centered_rank}; uncentered={uncentered_rank}",
        "Centered eigenvalues (top 10): " + ", ".join(f"{v:.8g}" for v in centered_values[:10]),
        "Uncentered eigenvalues (top 10): " + ", ".join(f"{v:.8g}" for v in uncentered_values[:10]),
        f"Cosine similarity (uncentered PC1, mean face): {metadata['cosine_uncentered_pc1_mean_face']:.8f}",
        "MSE by requested component count:",
        "M, centered MSE, uncentered MSE, centered used, uncentered used",
    ]
    for count in COMPONENT_COUNTS:
        lines.append(
            f"{count}, {errors['centered'][count]:.8f}, {errors['uncentered'][count]:.8f}, "
            f"{min(count, centered_rank)}, {min(count, uncentered_rank)}"
        )
    lines.extend((
        f"Smallest uncentered M matching centered M=10 MSE: {min_uncentered_for_centered_10}",
        f"Smallest uncentered M matching centered M=100 MSE: {min_uncentered_for_centered_100}",
        "M=1000 and M=4000 are capped at the available nonzero SVD components; no arbitrary null-space vectors are added.",
    ))
    (OUTPUT_DIR / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
