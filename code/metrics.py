"""Agreement metrics (always called agreement, never accuracy) and sampling helpers."""
import math

import numpy as np
import pandas as pd


def topk_any_match(ranked, classes, k):
    """ranked: list of class lists (best first); classes: list of sets. Share where top-k hits C."""
    hits = [bool(set(r[:k]) & c) for r, c in zip(ranked, classes)]
    return float(np.mean(hits)) if hits else float("nan")


def macro_f1(y_true, y_pred, labels):
    f = []
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    for c in labels:
        tp = np.sum((yt == c) & (yp == c))
        fp = np.sum((yt != c) & (yp == c))
        fn = np.sum((yt == c) & (yp != c))
        if tp + fp + fn == 0:
            continue
        f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) if f else float("nan")


def cohen_kappa(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if len(a) == 0:
        return float("nan")
    labels = sorted(set(a) | set(b))
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def agreement_row(name, ranked, classes, first, labels):
    top1 = [r[0] for r in ranked]
    return {"predictor": name, "n": len(ranked),
            "top1_any_match": topk_any_match(ranked, classes, 1),
            "top3_any_match": topk_any_match(ranked, classes, 3),
            "macro_f1_first_listed": macro_f1(first, top1, labels),
            "kappa_first_listed": cohen_kappa(first, top1)}


def seeded_sample(df, n, seed, key="rn"):
    """Deterministic draw: sort by key, then numpy permutation with the seed."""
    d = df.sort_values(key, kind="mergesort").reset_index(drop=True)
    if n >= len(d):
        return d
    idx = np.random.default_rng(seed).permutation(len(d))[:n]
    return d.iloc[np.sort(idx)].reset_index(drop=True)
