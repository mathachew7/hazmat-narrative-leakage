"""P5: freeze config, L1 classifiers with reporter-grouped out-of-fold prediction, C6 references, S1."""
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.naive_bayes import ComplementNB

from common import CLASSES, CODE, INTERIM, load_config, sha256_file, write_csv, write_json
from metrics import agreement_row
from p4_baselines import freq_order, population


def vectorize(cfg, train, test):
    f = cfg["features"]
    w = TfidfVectorizer(ngram_range=tuple(f["word_tfidf"]["ngram_range"]), min_df=f["word_tfidf"]["min_df"],
                        max_features=f["word_tfidf"]["max_features"], sublinear_tf=True, dtype=np.float32)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(f["char_tfidf"]["ngram_range"]),
                        min_df=f["char_tfidf"]["min_df"], max_features=f["char_tfidf"]["max_features"],
                        sublinear_tf=True, dtype=np.float32)
    xtr = sp.hstack([w.fit_transform(train), c.fit_transform(train)]).tocsr()
    xte = sp.hstack([w.transform(test), c.transform(test)]).tocsr()
    return xtr, xte


def oof(cfg, texts, y, labels, splits, with_cnb=True):
    """Out-of-fold class probabilities (columns ordered as `labels`)."""
    texts = np.asarray(texts, dtype=object)
    y = np.asarray(y)
    p_lr = np.zeros((len(y), len(labels)), dtype=np.float64)
    p_nb = np.zeros_like(p_lr) if with_cnb else None
    m = cfg["models"]
    for k, (tr, te) in enumerate(splits):
        t0 = time.time()
        xtr, xte = vectorize(cfg, texts[tr], texts[te])
        lr = LogisticRegression(C=m["lr"]["C"], solver="saga", max_iter=m["lr"]["max_iter"],
                                tol=m["lr"]["tol"], random_state=cfg["seed"])
        lr.fit(xtr, y[tr])
        p_lr[te] = _align(lr.predict_proba(xte), lr.classes_, labels)
        if with_cnb:
            nb = ComplementNB(alpha=m["cnb"]["alpha"]).fit(xtr, y[tr])
            p_nb[te] = _align(nb.predict_proba(xte), nb.classes_, labels)
        print(f"  fold {k} {time.time() - t0:.0f}s", flush=True)
    return p_lr, p_nb


def _align(p, have, labels):
    out = np.zeros((p.shape[0], len(labels)))
    for j, c in enumerate(have):
        out[:, labels.index(c)] = p[:, j]
    return out


def ranked(p, labels, order):
    pos = {c: i for i, c in enumerate(order)}
    tie = np.array([pos[c] for c in labels]) * 1e-12  # deterministic ties: class frequency order
    idx = np.argsort(-(p - tie), axis=1, kind="stable")
    return [[labels[j] for j in row] for row in idx]


def grouped_splits(cfg, groups):
    return list(GroupKFold(n_splits=cfg["folds"]["n_splits"], shuffle=True,
                           random_state=cfg["seed"]).split(np.zeros(len(groups)), groups=groups))


def random_splits(cfg, n):
    return list(KFold(n_splits=cfg["folds"]["n_splits"], shuffle=True, random_state=cfg["seed"]).split(np.zeros(n)))


def merge_cls(s):
    return "517+521" if s in ("517", "521") else s


def main():
    cfg = load_config()
    write_json({"config_sha256": sha256_file(os.path.join(CODE, "config.json")),
                "l0_rules_sha256": sha256_file(os.path.join(CODE, "l0_rules.json")),
                "frozen_before_p5": True}, "config_freeze.json")
    rep, pop = population()
    order = freq_order(pop)
    labels = CLASSES
    C = [set(c.split(";")) for c in pop["classes"]]
    first = pop["first_class"].tolist()
    groups = pop["reporter"].values
    gs = grouped_splits(cfg, groups)
    rows = []
    store = {"rn": pop["rn"].values}

    print("main grouped", flush=True)
    p_lr, p_nb = oof(cfg, pop["narrative"], first, labels, gs)
    store["p_lr"], store["p_nb"] = p_lr, p_nb
    r_lr = ranked(p_lr, labels, order)
    rows.append(agreement_row("L1_LR_grouped", r_lr, C, first, labels))
    rows.append(agreement_row("L1_CNB_grouped", ranked(p_nb, labels, order), C, first, labels))

    print("random folds", flush=True)
    p_r, _ = oof(cfg, pop["narrative"], first, labels, random_splits(cfg, len(pop)), with_cnb=False)
    rows.append(agreement_row("L1_LR_random_folds", ranked(p_r, labels, order), C, first, labels))

    print("permuted within mode", flush=True)
    rng = np.random.default_rng(cfg["seed"])
    perm = pop["narrative"].values.copy()
    for mode, idx in sorted(pop.groupby("mode").indices.items()):
        perm[idx] = perm[idx][rng.permutation(len(idx))]
    p_p, _ = oof(cfg, perm, first, labels, gs, with_cnb=False)
    rows.append(agreement_row("L1_LR_permuted_within_mode", ranked(p_p, labels, order), C, first, labels))

    print("structured fields only", flush=True)
    p_s, _ = oof(cfg, pop["what_how"], first, labels, gs, with_cnb=False)
    rows.append(agreement_row("structured_fields_only_LR", ranked(p_s, labels, order), C, first, labels))

    print("without shared narratives", flush=True)
    keep = ~pop["shared"].values
    sub = pop[keep].reset_index(drop=True)
    p_u, _ = oof(cfg, sub["narrative"], sub["first_class"].tolist(), labels,
                 grouped_splits(cfg, sub["reporter"].values), with_cnb=False)
    Cu = [c for c, k in zip(C, keep) if k]
    rows.append(agreement_row("L1_LR_grouped_without_shared", ranked(p_u, labels, order), Cu,
                              sub["first_class"].tolist(), labels))
    rows.append(agreement_row("L1_LR_grouped_main_on_unshared_subset", [r for r, k in zip(r_lr, keep) if k],
                              Cu, sub["first_class"].tolist(), labels))

    print("merged 517+521", flush=True)
    mlabels = [merge_cls(c) for c in labels if c != "521"]
    mfirst = [merge_cls(c) for c in first]
    morder = []
    for c in order:
        if merge_cls(c) not in morder:
            morder.append(merge_cls(c))
    Cm = [{merge_cls(x) for x in c} for c in C]
    pm_lr, pm_nb = oof(cfg, pop["narrative"], mfirst, mlabels, gs)
    store["pm_lr"], store["pm_nb"], store["mlabels"] = pm_lr, pm_nb, mlabels
    rows.append(agreement_row("L1_LR_grouped_merged_517_521", ranked(pm_lr, mlabels, morder), Cm, mfirst, mlabels))
    vc = pd.Series(mfirst).value_counts()
    rows.append(agreement_row("majority_merged_517_521", [morder] * len(pop), Cm, mfirst, mlabels))

    pd.to_pickle(store, os.path.join(INTERIM, "oof.pkl"))
    agree = pd.DataFrame(rows)
    base = pd.read_csv(os.path.join(os.path.dirname(CODE), "results", "baselines.csv"))
    write_csv(pd.concat([base, agree], ignore_index=True), "rq2_agreement.csv")

    # strata of the main LR (leak, length, mode, source, year)
    leak = pd.read_pickle(os.path.join(INTERIM, "leak.pkl"))["leak"].values
    nw = pop["narrative"].map(lambda t: len(str(t).split())).values
    strata = []
    def add(name, mask):
        m = np.asarray(mask)
        if m.sum() == 0:
            return
        r = agreement_row("L1_LR_grouped", [x for x, k in zip(r_lr, m) if k], [c for c, k in zip(C, m) if k],
                          [f for f, k in zip(first, m) if k], labels)
        mj = agreement_row("majority", [order] * int(m.sum()), [c for c, k in zip(C, m) if k],
                           [f for f, k in zip(first, m) if k], labels)
        strata.append({"stratum": name, "n": r["n"], "lr_top1": r["top1_any_match"],
                       "majority_top1": mj["top1_any_match"]})
    add("all", np.ones(len(pop), bool))
    add("no_leak_string", ~leak)
    add("leak_string", leak)
    add("words_10_24", (nw >= 10) & (nw < 25))
    add("words_25_plus", nw >= 25)
    for col in ["mode", "source", "year"]:
        for v in sorted(pop[col].unique()):
            add(f"{col}={v}", (pop[col] == v).values)
    write_csv(pd.DataFrame(strata), "rq2_strata.csv")

    # confusion (first-listed vs top-1), per class, top flows
    top1 = [r[0] for r in r_lr]
    cm = pd.crosstab(pd.Series(first, name="coded_first"), pd.Series(top1, name="predicted"))
    cm = cm.reindex(index=labels, columns=labels, fill_value=0)
    write_csv(cm.reset_index(), "rq2_confusion_counts.csv")
    write_csv(cm.div(cm.sum(axis=1), axis=0).reset_index(), "rq2_confusion_rownorm.csv")
    flows = [{"coded_first": a, "predicted": b, "n": int(cm.loc[a, b]),
              "share_of_coded_row": cm.loc[a, b] / cm.loc[a].sum()} for a in labels for b in labels if a != b]
    write_csv(pd.DataFrame(flows).sort_values(["n", "coded_first", "predicted"], ascending=[False, True, True]).head(10),
              "rq2_top_flows.csv")
    pc = []
    for c in labels:
        tp = int(cm.loc[c, c]); fn = int(cm.loc[c].sum() - tp); fp = int(cm[c].sum() - tp)
        pc.append({"class": c, "n_first_listed": tp + fn, "precision": tp / (tp + fp) if tp + fp else np.nan,
                   "recall": tp / (tp + fn) if tp + fn else np.nan,
                   "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan})
    write_csv(pd.DataFrame(pc), "rq2_per_class.csv")

    a = agree.set_index("predictor")["top1_any_match"]
    b = base.set_index("predictor")["top1_any_match"]
    crit = cfg["criteria"]["S1"]
    lr1, mj, l0, pm = a["L1_LR_grouped"], b["majority"], b["L0_keyword"], a["L1_LR_permuted_within_mode"]
    s1 = {"lr_grouped_top1": lr1, "majority_top1": mj, "l0_top1": l0, "permuted_top1": pm,
          "margin_vs_majority_points": 100 * (lr1 - mj), "margin_vs_l0_points": 100 * (lr1 - l0),
          "permuted_minus_majority_points": 100 * (pm - mj),
          "pass": bool(100 * (lr1 - mj) >= crit["margin_points"] and 100 * (lr1 - l0) >= crit["margin_points"]
                       and abs(100 * (pm - mj)) <= crit["permuted_within_points_of_majority"])}
    write_json({k: (round(float(v), 6) if not isinstance(v, bool) else v) for k, v in s1.items()}, "s1.json")
    print(agree.to_string())
    print(s1)


if __name__ == "__main__":
    main()
