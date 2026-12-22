"""Fully connected autoencoder on 8x8 digits: compare bottleneck sizes 2, 8 and 16."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write figures to files; no screen needed
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "digits_autoencoder.csv"
OUT = ROOT / "results"
EXPECTED_COUNTS = {"train": 1257, "validation": 270, "test": 270}
LATENT_DIMS = (2, 8, 16)
HIDDEN = 32  # same hidden width for every model; only the latent size d changes
SEED = 42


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


def main():
    OUT.mkdir(exist_ok=True)
    data = load_splits()
    for name, (ids, x) in data.items():
        print(f"  {name:<10} x shape {tuple(x.shape)}, values {x.min():.3f}..{x.max():.3f}")
    plot_examples(*data["train"], OUT / "train_examples.png")  # train only: test stays untouched

    batch = data["train"][1][:64]  # one batch of 64 training images, just to check shapes
    for d in LATENT_DIMS:
        torch.manual_seed(SEED)
        model = Autoencoder(d)
        z = model.encoder(batch)
        x_hat = model.decoder(z)
        print(f"d={d:<2}  x {tuple(batch.shape)} -> z {tuple(z.shape)} -> x_hat {tuple(x_hat.shape)}  "
              f"x_hat range {x_hat.min():.3f}..{x_hat.max():.3f}  params {count_params(model):,}")
    print("Parameters per layer (d=2):")
    for name, p in Autoencoder(2).named_parameters():
        print(f"  {name:<18} {str(tuple(p.shape)):<9} {p.numel():>5,}")


if __name__ == "__main__":
    main()
