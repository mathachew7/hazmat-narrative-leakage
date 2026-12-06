"""Round 2: near-duplicate narrative clusters (TF-IDF cosine at a frozen threshold, config_r2.json).

Exact duplicates (same normalized narrative) are one unique text. Near-duplicate edges between unique
texts are found with a TruncatedSVD candidate step and kept only if the exact TF-IDF cosine reaches the
frozen threshold. Clusters are connected components of those edges. No labels are used.
"""
import json
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from common import CODE, INTERIM, sha256_file


def load_config_r2():
    with open(os.path.join(CODE, "config_r2.json")) as f:
        return json.load(f)


def tfidf_unique(texts, cfg):
    v = cfg["near_duplicates"]["vectorizer"]
    vec = TfidfVectorizer(analyzer=v["analyzer"], ngram_range=tuple(v["ngram_range"]), min_df=v["min_df"],
                          sublinear_tf=v["sublinear_tf"], norm=v["norm"], dtype=np.float32)
    return vec.fit_transform(texts).tocsr()


def exact_cos(X, i, j, batch=200000):
    out = np.empty(len(i), dtype=np.float64)
    for s in range(0, len(i), batch):
        a = X[i[s:s + batch]]
        b = X[j[s:s + batch]]
        out[s:s + batch] = np.asarray(a.multiply(b).sum(axis=1)).ravel()
    return out


def candidate_edges(X, cfg, seed):
    c = cfg["near_duplicates"]["candidates"]
    thr = cfg["near_duplicates"]["threshold_cosine"]
    n = X.shape[0]
    k = min(c["top_k"], n - 1)
    z = TruncatedSVD(n_components=c["svd_components"], random_state=seed).fit_transform(X).astype(np.float32)
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    ii, jj = [], []
    step = 512
    for s in range(0, n, step):
        sim = z[s:s + step] @ z.T
        rows = np.arange(s, min(s + step, n))
        sim[rows - s, rows] = -1.0
        top = np.argpartition(-sim, k, axis=1)[:, :k]
        val = np.take_along_axis(sim, top, axis=1)
        keep = val >= c["svd_cosine_min"]
        r = np.repeat(rows, k).reshape(-1, k)[keep]
        t = top[keep]
        a, b = np.minimum(r, t), np.maximum(r, t)
        ii.append(a)
        jj.append(b)
    ii = np.concatenate(ii)
    jj = np.concatenate(jj)
    pairs = np.unique(np.stack([ii, jj], axis=1), axis=0) if len(ii) else np.zeros((0, 2), int)
    cos = exact_cos(X, pairs[:, 0], pairs[:, 1]) if len(pairs) else np.zeros(0)
    ok = cos >= thr
    return pairs[ok], {"candidate_pairs": int(len(pairs)), "verified_edges": int(ok.sum())}


def recall_check(X, edges, labels, cfg, seed):
    rc = cfg["near_duplicates"]["recall_check"]
    thr = cfg["near_duplicates"]["threshold_cosine"]
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(X.shape[0], size=min(rc["n_unique_texts"], X.shape[0]), replace=False))
    s = (X[sub] @ X[sub].T).toarray()
    iu = np.triu_indices(len(sub), 1)
    true = s[iu] >= thr
    a, b = sub[iu[0][true]], sub[iu[1][true]]
    eset = set(map(tuple, edges.tolist()))
    edge_hit = np.array([(x, y) in eset for x, y in zip(a, b)], bool)
    clus_hit = labels[a] == labels[b]
    return {"subset_unique_texts": int(len(sub)), "true_pairs": int(true.sum()),
            "edge_recall": float(edge_hit.mean()) if len(a) else None,
            "cluster_recall": float(clus_hit.mean()) if len(a) else None}


def build(pop, cfg, seed, cache=True):
    """Return per-report cluster ids (np.int64), and a summary dict."""
    p = os.path.join(INTERIM, "r2_neardup.pkl")
    key = sha256_file(os.path.join(CODE, "config_r2.json"))
    if cache and os.path.exists(p):
        d = pd.read_pickle(p)
        if d["key"] == key and len(d["cluster"]) == len(pop) and (d["rn"] == pop["rn"].values).all():
            return d["cluster"], d["summary"]
    texts = pop["norm_narr"].values
    uniq, inv = np.unique(texts, return_inverse=True)
    X = tfidf_unique(uniq, cfg)
    edges, info = candidate_edges(X, cfg, seed)
    g = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(uniq), len(uniq)))
    ncomp, lab = connected_components(g, directed=False)
    # canonical cluster id: smallest Report Number in the cluster, mapped to a dense rank
    cl_u = lab[inv]
    first_rn = pd.Series(pop["rn"].values).groupby(cl_u).min()
    order = first_rn.sort_values(kind="mergesort")
    remap = pd.Series(np.arange(len(order)), index=order.index)
    cluster = remap.loc[cl_u].values.astype(np.int64)
    sizes = pd.Series(cluster).value_counts()
    exact_groups = pd.Series(inv).value_counts()
    summary = dict(info)
    summary.update({
        "reports": int(len(pop)), "unique_texts": int(len(uniq)), "clusters": int(ncomp),
        "reports_in_exact_duplicate_groups": int(exact_groups[exact_groups > 1].sum()),
        "reports_in_multi_report_clusters": int(sizes[sizes > 1].sum()),
        "reports_near_not_exact": int(sizes[sizes > 1].sum() - exact_groups[exact_groups > 1].sum()),
        "largest_cluster": int(sizes.iloc[0]),
        "recall_check": recall_check(X, edges, lab, cfg, seed),
    })
    pd.to_pickle({"key": key, "rn": pop["rn"].values, "cluster": cluster, "summary": summary}, p)
    return cluster, summary
