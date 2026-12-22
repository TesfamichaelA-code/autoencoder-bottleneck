"""Fully connected autoencoder on 8x8 digits: compare bottleneck sizes 2, 8 and 16.

Run everything:      python autoencoder.py
Train + freeze only: python autoencoder.py --stage train
Test frozen models:  python autoencoder.py --stage test
"""
import argparse
import copy
import csv
import hashlib
import json
import platform
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write figures to files; no screen needed
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "digits_autoencoder.csv"
OUT = ROOT / "results"
CKPT = OUT / "checkpoints"
FROZEN = OUT / "frozen_setup.json"
EXPECTED_COUNTS = {"train": 1257, "validation": 270, "test": 270}
LATENT_DIMS = (2, 8, 16)
HIDDEN = 32  # same hidden width for every model; only the latent size d changes
SEED = 42
EPOCHS = 30
BATCH_SIZE = 64
LR = 1e-3  # Adam's standard default; fixed in advance, never tuned on test data
TRAIN_COLOR, VAL_COLOR, NEUTRAL = "#257de0", "#f47230", "#666666"


# ---------- data ----------

def load_splits(path=DATA):
    """Read the CSV, check it, and return {split: (ids, x)} with x scaled to [0, 1]."""
    with open(path, newline="") as f:
        header, *rows = list(csv.reader(f))
    assert header == ["sample_id", "split"] + [f"pixel_{i:02d}" for i in range(64)], "unexpected columns"

    ids = np.array([int(r[0]) for r in rows])
    split = np.array([r[1] for r in rows])
    pixels = np.array([[int(v) for v in r[2:]] for r in rows])  # int() fails on non-integer values

    counts = {s: int((split == s).sum()) for s in EXPECTED_COUNTS}
    assert len(rows) == 1797 and counts == EXPECTED_COUNTS, f"bad counts: {len(rows)} {counts}"
    assert set(split) == set(EXPECTED_COUNTS), f"unknown split names: {set(split)}"
    assert len(set(ids)) == len(ids), "duplicate sample_id"
    assert pixels.min() == 0 and pixels.max() == 16, f"pixel range {pixels.min()}..{pixels.max()}"
    print(f"Loaded {len(rows)} images, {pixels.shape[1]} pixels each. Counts: {counts}. "
          f"Pixel range {pixels.min()}..{pixels.max()} (integers).")

    x = torch.tensor(pixels / 16.0, dtype=torch.float32)  # same preprocessing for every run
    return {s: (torch.tensor(ids[split == s]), x[split == s]) for s in EXPECTED_COUNTS}


# ---------- model ----------

class Autoencoder(nn.Module):
    """Encoder 64 -> 32 -> d, decoder d -> 32 -> 64."""

    def __init__(self, d):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(64, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, d),                 # no activation: latent values can be any real number
        )
        self.decoder = nn.Sequential(
            nn.Linear(d, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, 64), nn.Sigmoid(),  # squashes outputs into (0, 1), like the targets
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------- training ----------

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def mse(model, x):
    """Mean squared error averaged over every image and every pixel of x."""
    model.eval()
    return nn.functional.mse_loss(model(x), x).item()


def mean_image_mse(x_train, x):
    """Reference point: MSE if we always predicted the average training image."""
    return ((x - x_train.mean(dim=0)) ** 2).mean().item()


def train_model(d, x_train, x_val):
    """Train one model from scratch. Return its lowest-validation-loss checkpoint and the per-epoch history."""
    set_seed()  # reseed for every model: fresh, repeatable initial weights
    model = Autoencoder(d)
    loader = DataLoader(TensorDataset(x_train), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))  # own generator: same batch order for every d
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    history, best = [], {"val": float("inf")}
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for (xb,) in loader:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(xb), xb)  # the target is the input itself: no labels
            loss.backward()
            optimizer.step()
        train_loss, val_loss = mse(model, x_train), mse(model, x_val)  # full-split MSE after the epoch
        history.append({"epoch": epoch, "train": train_loss, "val": val_loss})
        if val_loss < best["val"]:  # strictly lower: on a tie the earlier epoch is kept
            best = {"epoch": epoch, "val": val_loss, "state": copy.deepcopy(model.state_dict())}
    return best, history


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup_description():
    return {
        "preprocessing": "integer pixels / 16 -> float32 in [0, 1], one 64-value vector per image",
        "architecture": "64 -> 32 (ReLU) -> d (linear) -> 32 (ReLU) -> 64 (sigmoid)",
        "latent_dims": list(LATENT_DIMS), "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "optimizer": "Adam", "learning_rate": LR, "loss": "MSE, mean over images and pixels",
        "shuffle": "train split only, reshuffled every epoch by a generator seeded with 42 for every model",
        "checkpoint_rule": "lowest validation MSE over epochs 1-30, earliest epoch on ties",
        "seed": SEED,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": np.__version__, "matplotlib": matplotlib.__version__},
    }


def run_training(data):
    """Train all three models, save histories, checkpoints and curves, then freeze the setup."""
    CKPT.mkdir(parents=True, exist_ok=True)
    x_train, x_val = data["train"][1], data["validation"][1]
    rows, selection = [], {}
    for d in LATENT_DIMS:
        best, history = train_model(d, x_train, x_val)
        torch.save(best["state"], CKPT / f"ae_d{d}.pt")
        rows += [{"d": d, **h} for h in history]
        selection[str(d)] = {"params": count_params(Autoencoder(d)), "best_epoch": best["epoch"],
                             "best_val_mse": best["val"]}
        print(f"d={d:<2}  params {selection[str(d)]['params']:,}  best epoch {best['epoch']:>2}  "
              f"val MSE {best['val']:.5f}  (epoch-30 train {history[-1]['train']:.5f})")

    with open(OUT / "loss_history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["d", "epoch", "train_mse", "val_mse"])
        w.writerows([r["d"], r["epoch"], repr(r["train"]), repr(r["val"])] for r in rows)
    baseline = mean_image_mse(x_train, x_val)
    plot_curves(rows, selection, baseline, OUT / "loss_curves.png")

    frozen = {"setup": setup_description(), "selection": selection, "mean_image_val_mse": baseline,
              "checkpoint_sha256": {str(d): sha256(CKPT / f"ae_d{d}.pt") for d in LATENT_DIMS}}
    FROZEN.write_text(json.dumps(frozen, indent=2) + "\n")
    print(f"Setup frozen in {FROZEN.relative_to(ROOT)}")


# ---------- test evaluation (frozen checkpoints only) ----------

def load_frozen_model(d, frozen):
    path = CKPT / f"ae_d{d}.pt"
    assert sha256(path) == frozen["checkpoint_sha256"][str(d)], f"{path.name} changed after the freeze"
    model = Autoencoder(d)
    model.load_state_dict(torch.load(path))
    return model.eval()


@torch.no_grad()
def run_test(data):
    """Evaluate the frozen checkpoints on the test split once and save every number and figure."""
    frozen = json.loads(FROZEN.read_text())
    ids, x_test = data["test"]
    recon, per_image, results = {}, {}, {}
    for d in LATENT_DIMS:
        recon[d] = load_frozen_model(d, frozen)(x_test)
        sq = (recon[d] - x_test) ** 2
        per_image[d] = sq.mean(dim=1)  # one MSE per test image
        results[str(d)] = {**frozen["selection"][str(d)], "test_mse": sq.mean().item()}  # mean over images and pixels
        print(f"d={d:<2}  test MSE {results[str(d)]['test_mse']:.5f}")

    smallest = sorted(ids.tolist())[:2]
    worst_d2 = [ids[i].item() for i in per_image[2].argsort(descending=True)[:2]]
    shown = list(dict.fromkeys(smallest + worst_d2))  # keeps order, drops an ID listed twice
    summary = {"test_mse_by_d": results, "mean_image_test_mse": mean_image_mse(data["train"][1], x_test),
               "smallest_test_ids": smallest, "worst_d2_test_ids": worst_d2}
    (OUT / "test_results.json").write_text(json.dumps(summary, indent=2) + "\n")

    with open(OUT / "per_image_test_mse.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id"] + [f"mse_d{d}" for d in LATENT_DIMS])
        w.writerows([i.item()] + [repr(per_image[d][k].item()) for d in LATENT_DIMS] for k, i in enumerate(ids))

    labels = {i: "smallest ID" for i in smallest} | {i: f"d=2 worst #{n + 1}" for n, i in enumerate(worst_d2)}
    plot_reconstructions(ids, x_test, recon, per_image, shown, labels, OUT / "reconstructions.png")
    print(f"Shown test IDs: {shown}  (smallest {smallest}, d=2 worst {worst_d2})")


# ---------- figures ----------

def plot_examples(ids, x, path, n=8):
    """Show the first n images of a split as 8x8 grayscale pictures."""
    fig, axes = plt.subplots(1, n, figsize=(1.4 * n, 1.8))
    for ax, i, img in zip(axes, ids[:n], x[:n]):
        ax.imshow(img.reshape(8, 8), cmap="gray", vmin=0, vmax=1)  # fixed range: 0 = black, 1 = white
        ax.set_title(f"ID {i.item()}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(rows, selection, baseline, path):
    """One panel per d, sharing the y-axis: train and validation MSE per epoch, selected epoch marked."""
    fig, axes = plt.subplots(1, len(LATENT_DIMS), figsize=(12, 3.8), sharey=True)
    for ax, d in zip(axes, LATENT_DIMS):
        h = [r for r in rows if r["d"] == d]
        epochs = [r["epoch"] for r in h]
        ax.plot(epochs, [r["train"] for r in h], color=TRAIN_COLOR, lw=2, label="Train")
        ax.plot(epochs, [r["val"] for r in h], color=VAL_COLOR, lw=2, label="Validation")
        ax.axhline(baseline, color=NEUTRAL, lw=1, ls="--")
        best = selection[str(d)]
        ax.plot(best["best_epoch"], best["best_val_mse"], "o", ms=8, color=VAL_COLOR, mec="white", mew=2, clip_on=False)
        ax.annotate(f"selected: epoch {best['best_epoch']}\nval {best['best_val_mse']:.4f}",
                    (best["best_epoch"], best["best_val_mse"]), xytext=(-8, 18), textcoords="offset points",
                    ha="right", fontsize=9, color="#191919")
        ax.set_title(f"d = {d}  ({best['params']:,} parameters)", fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_xlim(1, EPOCHS)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean squared error")
    axes[-1].text(EPOCHS, baseline, "predict the average\ntraining image", ha="right", va="bottom",
                 fontsize=8, color=NEUTRAL)
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reconstructions(ids, x, recon, per_image, shown, labels, path):
    """Originals in the top row, one row per model below; same test IDs and same 0-1 grayscale everywhere."""
    index = {i.item(): k for k, i in enumerate(ids)}
    rows = [("Original", x, None)] + [(f"d = {d}", recon[d], per_image[d]) for d in LATENT_DIMS]
    fig, axes = plt.subplots(len(rows), len(shown), figsize=(2.1 * len(shown), 2.25 * len(rows)))
    for c, sid in enumerate(shown):
        k = index[sid]
        for r, (name, imgs, err) in enumerate(rows):
            ax = axes[r, c]
            ax.imshow(imgs[k].reshape(8, 8), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if err is not None:
                ax.set_xlabel(f"MSE {err[k].item():.3f}", fontsize=9)
            if c == 0:
                ax.set_ylabel(name, fontsize=11)
        axes[0, c].set_title(f"ID {sid}\n{labels[sid]}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["train", "test", "all"], default="all")
    stage = parser.parse_args().stage
    torch.set_num_threads(1)  # one CPU thread: removes thread-count differences in floating-point sums
    OUT.mkdir(exist_ok=True)
    data = load_splits()
    if stage in ("train", "all"):
        plot_examples(*data["train"], OUT / "train_examples.png")  # train only: test stays untouched
        run_training(data)
    if stage in ("test", "all"):
        run_test(data)


if __name__ == "__main__":
    main()
