"""Fully connected autoencoder on 8x8 digits: compare bottleneck sizes 2, 8 and 16."""
import copy
import csv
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
EXPECTED_COUNTS = {"train": 1257, "validation": 270, "test": 270}
LATENT_DIMS = (2, 8, 16)
HIDDEN = 32  # same hidden width for every model; only the latent size d changes
SEED = 42
EPOCHS = 30
BATCH_SIZE = 64
LR = 1e-3  # Adam's standard default; fixed in advance, never tuned on test data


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


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def mse(model, x):
    """Mean squared error averaged over every image and every pixel of x."""
    model.eval()
    return nn.functional.mse_loss(model(x), x).item()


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

    best, history = train_model(2, data["train"][1], data["validation"][1])
    print("epoch  train_mse  val_mse")
    for h in history:
        print(f"{h['epoch']:>5}  {h['train']:.5f}    {h['val']:.5f}{'  <- best' if h['epoch'] == best['epoch'] else ''}")
    print(f"d=2: selected epoch {best['epoch']}, validation MSE {best['val']:.5f}")


if __name__ == "__main__":
    main()
