# Extension 1: PCA baseline (pre-registered)

**Status: CONFIRMED by Tesfamichael on 23 Dec 2026, before any PCA code was written or run. This file is committed and pushed before the experiment, so git proves the order.**

## Question

PCA with k components is the best possible *linear* autoencoder with a k-number code: no linear encoder–decoder
pair can reconstruct the training data with lower squared error. Does our *nonlinear* autoencoder actually beat it at
the same code size, k = d = 2, 8, 16?

## Fixed design (decided before running)

- Fit PCA on the **train split only**: subtract the mean training image, then use an SVD for the top k directions. No randomness, so no seed is needed.
- Reconstruct each test image as `mean + (x − mean)·V_k·V_kᵀ`. The primary metric is test MSE, with the same definition as the main study (mean over all test images × 64 pixels) and **no clipping**. As a secondary number we also report MSE with outputs clipped to [0, 1], since the autoencoder's sigmoid outputs are always in that range.
- Compare against the frozen autoencoder test MSEs in `results/test_results.json`. Also report the per-image win counts, and PCA's parameter count (64·k + 64).
- Everything is written to `extension/` and never changes `results/`.

## Predictions (confirmed)

The reasoning uses only prior knowledge, not our data. From memory, and **not checked** (checking would mean running
the experiment), the top principal components of the scikit-learn digits data carry roughly 29% of the pixel variance
for k = 2, about two-thirds for k = 8 and about 85% for k = 16. Our autoencoders also had not converged after 30 epochs.

1. **k = 2:** PCA and the autoencoder are within ±10% of each other in test MSE (roughly a tie).
2. **k = 8:** PCA has a **lower** test MSE than the autoencoder.
3. **k = 16:** PCA has a **lower** test MSE than the autoencoder, by a larger margin than at k = 8.
4. **Unlike the autoencoder**, PCA's test MSE falls steadily as k grows: k = 16 beats k = 8.

**Interpretation, decided in advance:** if 2–4 hold, the 30-epoch nonlinear model does *not* beat the best linear compression. That would support the report's "not converged" limitation and weaken any claim that its nonlinearity is helping.
