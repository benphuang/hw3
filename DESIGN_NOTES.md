# CS520 Homework 3 Design Notes

## Problem 1: Eigenface

### Data and method

- Loaded all 143 training GIF images and 11 test GIF images from `eigenface/facial_data/`. The GIF files have no filename extension; Pillow identified and decoded them successfully.
- Converted each image to grayscale and flattened it in row-major order. Each image is 80 × 60 pixels, so `D = 4,800`; the data matrix is `143 × 4,800` with `float64` values in the original 0–255 pixel range.
- The selected test image is `subject15.normal`. I inspected it: it shows a clear, frontal face with a neutral expression.
- Computed right singular vectors from the centered and uncentered sample matrices. This avoids forming a 4,800 × 4,800 pixel covariance matrix. Centered covariance eigenvalues use the sample denominator `N−1`; uncentered second-moment eigenvalues use `N`.
- Eigenvector signs are fixed by making each vector's largest-magnitude entry positive. Numerical rank uses the threshold `max(matrix.shape) × float64_epsilon × largest_singular_value`. The Python and NumPy random seeds are both set to 0; SVD itself is deterministic for this run.
- Numerical ranks: centered `134`; uncentered `135`. The centered rank is below its theoretical maximum of `N−1 = 142`.

### Centered and uncentered reconstruction MSE

MSE is computed against the original grayscale test pixels before clipping reconstructions for image display. “Used components” shows how many nonzero numerical components were available for each requested `M`.

| Requested M | Centered MSE | Uncentered MSE | Centered components used | Uncentered components used |
|---:|---:|---:|---:|---:|
| 2 | 1725.9554 | 2098.2126 | 2 | 2 |
| 10 | 1068.4641 | 1083.9004 | 10 | 10 |
| 100 | 619.4620 | 624.8897 | 100 | 100 |
| 1000 | 572.7297 | 572.6796 | 134 | 135 |
| 4000 | 572.7297 | 572.6796 | 134 | 135 |

At `M=1000` and `M=4000`, all available nonzero components are used. The extra requested components are numerically null. The implementation omits arbitrary null-space vectors, giving the same deterministic reconstruction at both values of `M`.

The smallest uncentered component count whose MSE is no greater than the centered target was `M=12` for centered `M=10` (target MSE 1068.4641), and `M=102` for centered `M=100` (target MSE 619.4620). “Matches” here means reaches or beats the target MSE.

### Top eigenvalues

Values use the centered sample covariance and the uncentered second-moment matrix, respectively.

| Component | Centered eigenvalue | Uncentered eigenvalue |
|---:|---:|---:|
| 1 | 5,912,330.70985 | 174,664,320.614 |
| 2 | 3,071,858.85329 | 5,784,010.08924 |
| 3 | 1,934,419.07362 | 2,166,897.92164 |
| 4 | 1,515,199.90532 | 1,513,374.41278 |
| 5 | 1,005,162.52852 | 1,117,694.44137 |
| 6 | 865,703.06128 | 907,111.07197 |
| 7 | 581,581.61979 | 581,944.73884 |
| 8 | 510,870.56319 | 543,277.65586 |
| 9 | 403,610.63728 | 429,541.07382 |
| 10 | 310,843.47402 | 323,837.70982 |

The first uncentered eigenvector has cosine similarity `0.99997500` with the mean face. Its image is dominated by the average face shape and overall brightness.

Cosine similarity between uncentered component `k+1` and centered component `k`:

| Centered k | Uncentered k+1 | Cosine similarity |
|---:|---:|---:|
| 1 | 2 | 0.985683 |
| 2 | 3 | -0.492348 |
| 3 | 4 | -0.115320 |
| 4 | 5 | 0.100355 |
| 5 | 6 | -0.470371 |
| 6 | 7 | 0.097252 |
| 7 | 8 | 0.261560 |
| 8 | 9 | -0.350149 |
| 9 | 10 | -0.306563 |

Only the first shifted pair has a strong signed cosine similarity. Components 2–9 under this shifted comparison have absolute similarities below 0.5, so the remaining directions do not closely match one-to-one under this ordering.

### Eigenface visual observations

The images use per-component min-max scaling to grayscale. These descriptions refer to the generated centered grid (`out/p1/eigenfaces_centered_grid.png`):

1. Broad left-to-right brightness contrast across the head and background.
2. Dark face and neck against a bright outer region, emphasizing the head silhouette.
3. Strong dark-to-light side contrast across the face and background.
4. Bright forehead and side rim around a darker facial center.
5. The eye region, nose, and mouth appear as dark facial features within the head outline.
6. A bright forehead with a dark horizontal eye region and pronounced head silhouette.
7. A dark horizontal band across the eyes with lighter regions around the head.
8. Facial features appear with uneven brightness around the sides of the head.
9. Eye and nose details appear over a broad side-to-side brightness variation.
10. Facial features appear inside overlapping light and dark head contours.

The uncentered grid is similar for components 2–10 in broad appearance, while component 1 is the average-face direction. This is consistent with the measured near-unit cosine similarity between uncentered component 1 and the mean face.

### Artifacts

`eigenface/eigenface.py` produces the outputs in `out/p1/`: original and individual reconstructions for both methods, combined reconstruction figures, individual eigenface images and 2 × 5 grids, `mse.csv`, `eigenvalues.csv`, `eigenvector_similarities.csv`, `summary.json`, and `summary.txt`.

Problem 1 has been run and these measurements and images come from that run. Problem 2 is documented below.

## Problem 2: Convolutional VAE on MNIST

### Environment and data

- Python `3.11.18`; PyTorch `2.15.0+cu132`; torchvision `0.29.2+cu132`; NumPy `1.26.4`; Pillow `13.0.0`; Matplotlib `3.11.2`.
- Training device: NVIDIA RTX A4000, CUDA. The model and click program select CPU when CUDA is unavailable; CPU training was not run.
- Random seeds: Python, NumPy, and PyTorch `534`; fixed-seed checkpoint validation uses PyTorch seed `535`.
- Dataset: 60,000 training PNGs and 10,000 test PNGs, each 28 × 28 grayscale. Test labels are complete. The supplied `train_label.txt` contains labels for only 24,576 of the 60,000 training images. Training does not use labels; the dataset reader returns `-1` for missing train labels.
- Images are converted to float tensors in `[0, 1]` and shaped `(1, 28, 28)`. No other preprocessing is applied.

### Architecture

The model has 309,221 trainable parameters: 132,324 in the encoder and 176,897 in the decoder. Full layer shapes and counts are in `out/p2/architecture.txt`; a shape diagram is in `out/p2/architecture.png`.

| Part | Layer | Kernel / stride / padding | Output shape (per image) | Parameters |
|---|---|---|---:|---:|
| Encoder | Conv2d 1→32 + LeakyReLU(0.2) | 4 / 2 / 1 | 32×14×14 | 544 |
| Encoder | Conv2d 32→64 + LeakyReLU(0.2) | 4 / 2 / 1 | 64×7×7 | 32,832 |
| Encoder | Conv2d 64→128 + LeakyReLU(0.2) | 3 / 1 / 1 | 128×7×7 | 73,856 |
| Encoder | Mean head Conv2d 128→2 | 7 / 1 / 0 | 2 | 12,546 |
| Encoder | Log-variance head Conv2d 128→2 | 7 / 1 / 0 | 2 | 12,546 |
| Decoder | ConvTranspose2d 2→128 + LeakyReLU(0.2) | 7 / 1 / 0 | 128×7×7 | 12,672 |
| Decoder | ConvTranspose2d 128→64 + LeakyReLU(0.2) | 4 / 2 / 1 | 64×14×14 | 131,136 |
| Decoder | ConvTranspose2d 64→32 + LeakyReLU(0.2) | 4 / 2 / 1 | 32×28×28 | 32,800 |
| Decoder | Conv2d 32→1 + Sigmoid | 3 / 1 / 1 | 1×28×28 | 289 |

- The encoder uses only convolutions and activations; it contains no `Linear` layers. The final mean and log-variance heads have no activation so their two-dimensional outputs can take unrestricted real values.
- The second head predicts `log σ²`. Log variance can be any real number and is converted to a positive standard deviation with `exp(0.5 * logvar)`. A squared output would constrain the prediction and would not naturally represent log variance.
- Reparameterization computes `z = μ + exp(0.5 logvar) * ε`, where `ε` is standard normal. This puts randomness in `ε` while leaving the path from `μ` and `logvar` differentiable for gradient training.
- The decoder uses a sigmoid output for Bernoulli pixels in `[0, 1]`; the reconstruction term is binary cross entropy. This corresponds to a fixed Bernoulli decoder likelihood rather than a learned pixel variance.

### Training and convergence

- Optimizer: Adam, learning rate `0.001`; batch size `128`; `β=1`; no learning-rate schedule.
- Maximum epochs: `50`. Early stopping starts after epoch 10 and triggers after 6 consecutive epochs where test ELBO fails to improve by at least `0.05` nats/image. Training stopped at epoch 47; the best checkpoint is from epoch 41.
- Loss is negative ELBO per image: summed BCE plus `β` times the summed closed-form KL, divided by batch size. Train/test total, reconstruction, and KL terms are in `out/p2/training_log.csv`.
- At best epoch 41, training loss was `144.0100` (`137.2831` reconstruction + `6.7269` KL) nats/image. The sampled validation loss logged for that epoch was `146.1740` (`139.4169` + `6.7571`) nats/image.
- After saving and loading the best checkpoint, a fixed-seed validation pass (seed 535) measured `146.1426` (`139.3855` reconstruction + `6.7571` KL) nats/image. Repeating that pass changed the three reported values by at most `4.9e-8`, which verifies that the saved weights reproduce the fixed-seed result.
- `out/p2/loss_curves.png` contains the train/test ELBO and separate terms. The test curve is noisier because the validation reconstruction samples `z` from the posterior.

### Latent means and click examples

- Encoded the 10,000 labeled test images and plotted the posterior means with `tab10`; the saved arrays are `out/p2/latent_means.npy` and `out/p2/latent_labels.npy`.
- Observed layout: digit 0 is concentrated in the upper region; digit 1 forms the clearest separate group on the right; digit 2 is mostly left-center; digit 6 is mainly upper-middle. Digits 3, 5, and 8 overlap in the lower-left/central region. Digits 4, 7, and 9 overlap near the lower middle, with some overlap from 1 and 8. These are visual descriptions of `out/p2/latent_scatter.png`.
- Full coordinate ranges: `z1 ∈ [-4.1773, 2.9730]`; `z2 ∈ [-3.5704, 4.1520]`. The plot limits use the 0.5th–99.5th percentile ranges with padding: `z1 [-3.3558, 2.8386]`, `z2 [-3.4003, 3.5314]`.
- Four decoder examples are in `out/p2/click_examples/`: test-set points selected near the means of labels 0, 1, and 7, plus a point midway between the label-0 and label-1 means. The examples show recognizable 0 and 1 shapes; the between-cluster point is less digit-like.
- `mnistvae/ClickGenerative.py` loads the saved checkpoint, recomputes the test means, and decodes clicks from the latent axes. I ran it from `/tmp` with Matplotlib's non-interactive `Agg` backend and `--simulate-click`; the callback produced a `(28, 28)` image. I did not test a live graphical window.

### Artifacts and limitations

- The trained checkpoint is `mnistvae/model/VAE.pt`, matching the starter's existing `mnistvae/model/` layout. It contains the state dict, latent size, training settings, best epoch, and fixed-seed validation score.
- Problem 2 outputs are in `out/p2/`: architecture text/diagram, training log, loss curves, test latent scatter and arrays, summaries, and four click examples.
- The incomplete training-label file did not affect optimization because labels are unused for VAE training; all test labels were available for the latent plot.
- The 47-epoch training completed with exit code 0. On this NFS-backed home directory, Python's multiprocessing cleanup printed non-fatal `Device or resource busy` warnings for temporary `.nfs*` files during worker shutdown; all checkpoints and report artifacts were written successfully.
