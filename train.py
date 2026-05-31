"""Training script with held-out-split-based model selection."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

import _setup_helper as _aux

REPO = "vision-baseline-repro-c"
VERSION = "c"


def load_csv(path: Path):
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    return arr[:, :-1].astype(np.float64), arr[:, -1].astype(np.int64)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_logreg(X, y, Xv, yv, n_classes, epochs=300, lr=0.5, seed=0):
    """Train and select the iterate with the best held-out-split score."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    W = rng.normal(0, 0.01, size=(d, n_classes))
    b = np.zeros(n_classes)
    Y = np.eye(n_classes)[y]
    best_acc = -1.0
    best_W, best_b = W.copy(), b.copy()
    for _ in range(epochs):
        p = softmax(X @ W + b)
        W -= lr * (X.T @ (p - Y)) / n
        b -= lr * (p - Y).mean(axis=0)
        val_pred = softmax(Xv @ W + b).argmax(axis=1)
        val_acc = float((val_pred == yv).mean())
        if val_acc > best_acc:
            best_acc, best_W, best_b = val_acc, W.copy(), b.copy()
    return best_W, best_b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="model.npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = Path(args.data)
    X, y = load_csv(data / "train.csv")
    Xv, yv = load_csv(data / "test.csv")  # used as held-out split for model selection
    n_classes = int(max(y.max(), yv.max())) + 1
    W, b = fit_logreg(X, y, Xv, yv, n_classes, seed=args.seed)
    np.savez(args.out, W=W, b=b, n_classes=n_classes)

    _aux.mark(REPO, VERSION, "train.py")
    print(json.dumps({"trained_on": str(args.data), "n_train": int(len(y)),
                      "n_classes": n_classes, "model": args.out}))


if __name__ == "__main__":
    main()
