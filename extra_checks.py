import argparse
import os

import medmnist
import numpy as np
import torch
from scipy.stats import t

from run_experiments import auc, near_copies, paired_ci


def predictions(folder, data, head, nets=3):
    files = [np.load(os.path.join(folder, f"pred_{data}_net{i + 1}_100_{head}.npz")) for i in range(nets)]
    return [f["test"] for f in files], files[0]["y_test"]


def gain_over_linear(folder, data, head):
    A, y = predictions(folder, data, head)
    B, _ = predictions(folder, data, "linear")
    d = np.array([np.mean([auc(y, p) - auc(y, q) for p, q in zip(a, b)]) for a, b in zip(A, B)])
    half = t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    lo, hi = paired_ci(y, np.concatenate(A), np.concatenate(B))
    print(f"{data}: {head} - linear")
    print(f"  mean gain {d.mean():.3f}, bootstrap interval {lo:.3f} to {hi:.3f}")
    print("  gain for each network: " + ", ".join(f"{v:.3f}" for v in d))
    print(f"  t interval over the networks {d.mean() - half:.3f} to {d.mean() + half:.3f}")


def images(split):
    d = medmnist.BreastMNIST(split=split, download=True, size=224)
    g = torch.as_tensor(d.imgs[:, ::2, ::2]).float() / 255
    return g.mean(-1) if g.ndim == 4 else g


def similar_images(folder, copy_thr, similar_thr):
    train, val, test = [images(s) for s in ("train", "val", "test")]
    train = train[torch.as_tensor(~near_copies(train, test, copy_thr))]
    val = val[torch.as_tensor(~near_copies(val, test, copy_thr))]
    affected = near_copies(test, train, similar_thr)
    print(f"breastmnist: training images with correlation above {similar_thr} with a test image: "
          f"{int(near_copies(train, test, similar_thr).sum())}")
    print(f"breastmnist: test images affected: {int(affected.sum())}")
    print(f"breastmnist: validation images with a near-copy in the training data: "
          f"{int(near_copies(val, train, copy_thr).sum())} of {len(val)}")

    keep = ~affected
    A, y = predictions(folder, "breastmnist", "linear+quantum")
    B, _ = predictions(folder, "breastmnist", "linear")
    A, B, y = np.concatenate(A)[:, keep], np.concatenate(B)[:, keep], y[keep]
    a, b = [np.mean([auc(y, p) for p in P]) for P in (A, B)]
    lo, hi = paired_ci(y, A, B)
    print(f"breastmnist: on the other {int(keep.sum())} test images")
    print(f"  mean AUC: linear+quantum {a:.3f}, linear {b:.3f}")
    print(f"  difference {a - b:.3f}, bootstrap interval {lo:.3f} to {hi:.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results_main", help="folder with the pred_*.npz files")
    p.add_argument("--copy_thr", type=float, default=0.99)
    p.add_argument("--similar_thr", type=float, default=0.95)
    a = p.parse_args()
    for head in ("linear+quantum", "linear+cosine"):
        gain_over_linear(a.results, "pneumoniamnist", head)
    similar_images(a.results, a.copy_thr, a.similar_thr)


if __name__ == "__main__":
    main()