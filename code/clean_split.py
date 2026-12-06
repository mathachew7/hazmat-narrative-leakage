"""Leakage-aware cross-validation folds for report narratives.

Two sources of leakage are handled:
  1. the same filer (reporter) in training and test folds, and
  2. the same or nearly the same narrative text (template copies) in training and test folds.

Method (same rules as round 2, config_r2.json "near_duplicates" and "CLEAN"):
  - normalize text (lowercase, collapse white space), TF-IDF over word 1-2 grams of the unique texts,
  - near-duplicate edge if the exact TF-IDF cosine is at least --threshold (default 0.9); candidates come
    from TruncatedSVD neighbours, so very rare pairs can be missed (round 2 measured the recall),
  - clusters = connected components of those edges,
  - folds = GroupKFold over connected components of reporter groups joined through shared clusters;
  - if one component holds more than half of the rows (one fold cannot hold it), fall back to folds by
    reporter and mark every test row whose cluster also occurs in its training folds as "purge" (score
    those rows separately or drop them).

Usage:
  python clean_split.py IN.csv OUT.csv --text COL --group COL [--folds 5] [--seed 20261205] [--threshold 0.9]
OUT.csv has: row (0-based input row), cluster, fold, purge.
"""
import argparse

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold

from neardup import candidate_edges, tfidf_unique


def norm(s):
    return " ".join(str(s).split()).lower()


def near_dup_clusters(texts, threshold=0.9, seed=20261205, svd_components=256, top_k=50, svd_cosine_min=0.8):
    cfg = {"near_duplicates": {"threshold_cosine": threshold,
                               "vectorizer": {"analyzer": "word", "ngram_range": [1, 2], "min_df": 2,
                                              "sublinear_tf": True, "norm": "l2"},
                               "candidates": {"svd_components": svd_components, "top_k": top_k,
                                              "svd_cosine_min": svd_cosine_min}}}
    t = np.array([norm(x) for x in texts], dtype=object)
    uniq, inv = np.unique(t, return_inverse=True)
    if len(uniq) < 3:
        return inv.astype(np.int64)
    X = tfidf_unique(uniq, cfg)
    cfg["near_duplicates"]["candidates"]["svd_components"] = int(min(svd_components, X.shape[1] - 1, len(uniq) - 1))
    edges, _ = candidate_edges(X, cfg, seed)
    g = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(uniq),) * 2)
    _, lab = connected_components(g, directed=False)
    return lab[inv].astype(np.int64)


def clean_folds(groups, cluster, n_splits=5, seed=20261205):
    """Return (fold, purge, info). groups: array of group labels; cluster: near-duplicate cluster ids."""
    gid, _ = pd.factorize(np.asarray(groups), sort=True)
    ng = gid.max() + 1
    n = len(gid)
    m = sp.coo_matrix((np.ones(n), (gid, ng + cluster)), shape=(ng + cluster.max() + 1,) * 2)
    _, lab = connected_components(m, directed=False)
    comp = lab[gid]
    largest = float(pd.Series(comp).value_counts(normalize=True).iloc[0])
    fallback = largest > 0.5 or len(np.unique(comp)) < n_splits
    by = gid if fallback else comp
    fold = np.full(n, -1)
    for k, (_, te) in enumerate(GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                                .split(np.zeros(n), groups=by)):
        fold[te] = k
    purge = np.zeros(n, bool)
    if fallback:
        for k in range(n_splits):
            te = fold == k
            purge[te] = np.isin(cluster[te], np.unique(cluster[~te]))
    return fold, purge, {"largest_component_share": largest, "fallback_to_group_folds_with_purge": bool(fallback),
                         "purged_rows": int(purge.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--text", required=True); ap.add_argument("--group", required=True)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--threshold", type=float, default=0.9)
    a = ap.parse_args()
    d = pd.read_csv(a.inp, dtype=str, keep_default_na=False)
    cl = near_dup_clusters(d[a.text].values, a.threshold, a.seed)
    fold, purge, info = clean_folds(d[a.group].map(norm).values, cl, a.folds, a.seed)
    pd.DataFrame({"row": np.arange(len(d)), "cluster": cl, "fold": fold, "purge": purge}).to_csv(a.out, index=False)
    print(info)


if __name__ == "__main__":
    main()
