# How small can the representation be?

A fully connected autoencoder in PyTorch that compresses 8×8 handwritten digits (64 pixels) into a code of
d = 2, 8 or 16 numbers and rebuilds the image from it. All three models are trained under identical conditions.
They are compared on held-out test reconstruction error (MSE) and on reconstructions of the same test images.

The code was written with AI assistance; I reviewed each step.

## Setup

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). Everything runs on a CPU.

```bash
uv sync                          # creates .venv with the exact versions in uv.lock
```

Without uv, the plain pip equivalent is:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.5.5 matplotlib==3.11.2
```

| Package    | Version     |
|------------|-------------|
| Python     | 3.12.13     |
| torch      | 2.16.0+cpu  |
| numpy      | 2.5.5       |
| matplotlib | 3.11.2      |

**Random seed: 42.** It seeds torch, numpy, Python's `random` and the DataLoader's shuffle generator, and it is reset before each model is built.

## Dataset

The script expects the supplied file at `data/digits_autoencoder.csv`. It has 1,797 rows: `sample_id`, `split`
(train 1,257 / validation 270 / test 270) and `pixel_00`–`pixel_63` (integers 0–16, row-major). There are no labels.
The script checks the counts and the pixel range on every run and stops if they are wrong.

## Run

```bash
uv run python autoencoder.py                  # everything: train, freeze, test, figures (about 10 s on a CPU)
uv run python autoencoder.py --stage train    # train all three models and freeze the setup
uv run python autoencoder.py --stage test     # evaluate the frozen checkpoints on the test split
uv run python build_docs.py                   # rebuild docs/report.pdf and docs/slides.pdf from results/ (needs Google Chrome)
```

## Interactive page (`web/`)

**Live:** https://tesfamichaela-code.github.io/autoencoder-bottleneck/

`web/index.html` runs the frozen d = 2 decoder live in the browser. Drag a point in the 2-D latent plane and the
decoder draws the 8×8 digit. The page also shows the 270 encoded test digits, a grid of decodes across the plane,
and the results table (autoencoder vs the PCA baseline). It needs no server: open the file directly, or use GitHub Pages.
`uv run python web/export_web_data.py` regenerates `web/data.js` from `results/` and `extension/`. On load, the page
checks its JavaScript decoder against outputs saved from PyTorch.

## Extension: PCA baseline (`extension/`)

The predictions were pre-registered in `extension/PREDICTIONS.md` before any PCA code existed. Run with
`uv run python extension/pca_baseline.py`; results are in `extension/RESULTS.md`. It writes nothing to `results/`.

## Outputs (`results/`)

| File | Contents |
|---|---|
| `loss_history.csv` | Train and validation MSE (full split) after every epoch, for each d |
| `loss_curves.png` | The same curves, with the selected checkpoint marked |
| `checkpoints/ae_d{2,8,16}.pt` | The selected (lowest-validation-MSE) weights for each model |
| `frozen_setup.json` | Full setup, selected epochs, parameter counts, and SHA-256 fingerprints of the checkpoints |
| `test_results.json` | Test MSE per model (mean over all test images and pixels), with parameter counts |
| `per_image_test_mse.csv` | Per-image test MSE for every test image under each model |
| `reconstructions.png` | Originals and reconstructions of the same test IDs (two smallest IDs + the two worst for d = 2), on a fixed 0–1 grayscale |
| `train_examples.png` | A few training images, as a check on the data |

## Protocol (how the evaluation stays honest)

- **Train** updates the weights. **Validation** picks each model's checkpoint: the lowest validation MSE, with ties going to the earliest epoch. **Test** is used once, at the end.
- Training ends by writing `frozen_setup.json`. The test stage refuses to run if any checkpoint's fingerprint no longer matches it.
- The git history shows the order: the frozen setup was committed and pushed *before* the first test result existed. `build_docs.py` reads both commit IDs straight from git and prints them in the report.
- Every number in the report and slides is inserted by `build_docs.py` from the files in `results/`. None is typed by hand.

## Reproducibility

Two full training runs produced byte-identical histories, checkpoints and freeze files. A fresh clone run with the
single command above reproduced the committed `test_results.json` exactly. The script uses one CPU thread to remove
thread-count differences in floating-point sums. On a different CPU or operating system, the last digits may still differ slightly.

## Sources

- scikit-learn, *Optical recognition of handwritten digits* (`load_digits`): https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
- PyTorch tutorial, *Optimizing model parameters*: https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
- B. Gulilat, *Learning Without Labels: Autoencoders and Representation Learning* (training slides, i-Cog Labs, Dec 2026)
