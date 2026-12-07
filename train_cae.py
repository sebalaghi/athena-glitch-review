"""Train a masked CAE using user-supplied local clean 64-point scan windows."""
import argparse
from pathlib import Path

import numpy as np

from cae import CAE, PATCH, corrupt, preprocess


def training_batch(windows, rng):
    features, targets, masks = [], [], []
    for index in rng.integers(len(windows), size=48):
        clean = windows[index]
        width = int(rng.integers(1, 4) if rng.random() < .5 else rng.integers(6, 11))
        observed, mask = corrupt(clean, rng, width, bool(rng.integers(2)))
        x, offset, scale = preprocess(observed, mask)
        features.append(x)
        targets.append((clean - offset) / scale)
        masks.append(mask)
    return np.asarray(features), np.asarray(targets, dtype="f"), np.asarray(masks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path, help="Local .npy array of shape (N, 64)")
    parser.add_argument("weights", type=Path, help="New .npz file for local model weights")
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--seed", type=int, default=2407)
    args = parser.parse_args()
    if args.weights.suffix != ".npz" or args.weights.exists() or args.steps <= 0:
        parser.error("Choose a new .npz output file and a positive number of steps.")
    windows = np.load(args.windows, allow_pickle=False)
    if not isinstance(windows, np.ndarray) or windows.ndim != 2 or windows.shape[1] != PATCH or not len(windows):
        parser.error("Supply a nonempty .npy array of shape (N, 64).")
    windows = np.asarray(windows, dtype=float)
    if not np.isfinite(windows).all():
        parser.error("All windows must contain finite values.")
    rng = np.random.default_rng(args.seed)
    model = CAE(rng)
    for _ in range(args.steps):
        model.train(*training_batch(windows, rng))
    model.save(args.weights)
    print(f"Saved local weights to {args.weights}")


if __name__ == "__main__":
    main()
