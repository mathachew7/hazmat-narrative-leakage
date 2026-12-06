"""Round 2: majority-baseline check, flag precision, leakage under grouped splits, transformer comparison. Design frozen in config_r2.json.

Writes results/round2.json plus r2_*.csv / r2_*.json. Earlier result files are not touched.
Usage: round2.py [--no-cache]   (--no-cache recomputes the LR out-of-fold runs instead of reusing
data/interim/r2_oof.pkl; the transformer cache is handled by r2_transformer.py).
"""
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import ComplementNB

from common import CLASSES, CODE, INTERIM, RAW, RESULTS, load_config, report_number, sha256_file, write_csv, write_json
from metrics import agreement_row, cohen_kappa, wilson
from neardup import build, load_config_r2
from r2_transformer import design_key
from p4_baselines import freq_order, population
from p5_models import _align, grouped_splits, random_splits, ranked, vectorize
from packets import PACKET_DIR, supported

LABELS = CLASSES
K = len(LABELS)


# ---------- fitting ----------
def _fold(cfg, texts, y, tr, te, with_cnb):
    xtr, xte = vectorize(cfg, texts[tr], texts[te])
    m = cfg["models"]
    lr = LogisticRegression(C=m["lr"]["C"], solver="saga", max_iter=m["lr"]["max_iter"],
                            tol=m["lr"]["tol"], random_state=cfg["seed"]).fit(xtr, y[tr])
    p_lr = _align(lr.predict_proba(xte), lr.classes_, LABELS)
    p_nb = None
    if with_cnb:
        nb = ComplementNB(alpha=m["cnb"]["alpha"]).fit(xtr, y[tr])
        p_nb = _align(nb.predict_proba(xte), nb.classes_, LABELS)
    return te, p_lr, p_nb


def oof_parallel(cfg, texts, y, splits, with_cnb, n_jobs):
    texts = np.asarray(texts, dtype=object)
    y = np.asarray(y)
    out = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_fold)(cfg, texts, y, tr, te, with_cnb) for tr, te in splits)
    p_lr = np.zeros((len(y), K))
    p_nb = np.zeros((len(y), K)) if with_cnb else None
    for te, a, b in out:
        p_lr[te] = a
        if with_cnb:
            p_nb[te] = b
    return p_lr, p_nb


def fold_ids(splits, n):
    f = np.full(n, -1)
    for k, (_, te) in enumerate(splits):
        f[te] = k
    return f


# ---------- metrics with cluster bootstrap ----------
def group_counts(top1, C, first, gid, ng):
    """Per group: n, any-match hits, and per-class tp/fp/fn (first-listed vs top-1)."""
    hit = np.array([t in c for t, c in zip(top1, C)], float)
    li = {c: i for i, c in enumerate(LABELS)}
    yt = np.array([li[c] for c in first])
    yp = np.array([li[c] for c in top1])
    n = np.bincount(gid, minlength=ng).astype(float)
    h = np.bincount(gid, weights=hit, minlength=ng)
    tp = np.zeros((ng, K)); fp = np.zeros((ng, K)); fn = np.zeros((ng, K))
    eq = yt == yp
    np.add.at(tp, (gid[eq], yt[eq]), 1)
    np.add.at(fp, (gid[~eq], yp[~eq]), 1)
    np.add.at(fn, (gid[~eq], yt[~eq]), 1)
    return n, h, tp, fp, fn


def stats_from(w, cnt):
    n, h, tp, fp, fn = cnt
    t1 = (w @ h) / (w @ n)
    TP, FP, FN = w @ tp, w @ fp, w @ fn
    d = 2 * TP + FP + FN
    f1 = np.where(d > 0, 2 * TP / np.where(d > 0, d, 1), np.nan)
    return t1, float(np.nanmean(f1))


def boot_weights(ng, reps, seed):
    rng = np.random.default_rng(seed)
    return [np.bincount(rng.integers(0, ng, ng), minlength=ng).astype(float) for _ in range(reps)]


def evaluate(name, p, order, C, first, gid, ng, W, folds=None):
    r = ranked(p, LABELS, order)
    row = agreement_row(name, r, C, first, LABELS)
    top1 = [x[0] for x in r]
    cnt = group_counts(top1, C, first, gid, ng)
    bs = np.array([stats_from(w, cnt) for w in W])
    row.update({"top1_lo": np.percentile(bs[:, 0], 2.5), "top1_hi": np.percentile(bs[:, 0], 97.5),
                "macro_f1_lo": np.percentile(bs[:, 1], 2.5), "macro_f1_hi": np.percentile(bs[:, 1], 97.5)})
    if folds is not None:
        hit = np.array([t in c for t, c in zip(top1, C)], float)
        per = [float(hit[folds == k].mean()) for k in sorted(set(folds)) if k >= 0]
        row.update({"fold_top1_mean": float(np.mean(per)), "fold_top1_sd": float(np.std(per, ddof=1)),
                    "fold_top1_min": float(np.min(per)), "fold_top1_max": float(np.max(per))})
    return row, cnt


def paired(name, a, b, W):
    d = np.array([stats_from(w, a)[0] - stats_from(w, b)[0] for w in W])
    f = np.array([stats_from(w, a)[1] - stats_from(w, b)[1] for w in W])
    pa, pb = stats_from(np.ones(len(a[0])), a), stats_from(np.ones(len(b[0])), b)
    return {"contrast": name, "top1_diff_points": 100 * (pa[0] - pb[0]),
            "top1_diff_lo": 100 * np.percentile(d, 2.5), "top1_diff_hi": 100 * np.percentile(d, 97.5),
            "macro_f1_diff_points": 100 * (pa[1] - pb[1]),
            "macro_f1_diff_lo": 100 * np.percentile(f, 2.5), "macro_f1_diff_hi": 100 * np.percentile(f, 97.5)}


def sub(cnt, mask_groups=None):
    return cnt


# ---------- sections ----------
def manifest():
    """M6: hashes of the design and criteria files; modification times only for hand-written files."""
    hand = ["code/config.json", "code/l0_rules.json", "code/config_r2.json", "code/config_r2_transformer.json"]
    gen = ["results/config_freeze.json", "results/l0_freeze.json"]
    root = os.path.dirname(CODE)
    out = {"note": "No version-control commit exists for this folder; modification times are file-system "
                   "times and are not independent proof of when a file was written. SHA-256 values let a "
                   "reader check that the files used are the files described."}
    files = []
    for f in hand + gen:
        p = os.path.join(root, f)
        e = {"file": f, "sha256": sha256_file(p)}
        if f in hand:
            e["mtime_utc"] = dt.datetime.fromtimestamp(os.path.getmtime(p), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        files.append(e)
    out["files"] = files
    fz = json.load(open(os.path.join(root, "results/config_freeze.json")))
    out["config_json_matches_p5_freeze"] = fz["config_sha256"] == files[0]["sha256"]
    out["l0_rules_matches_p5_freeze"] = fz["l0_rules_sha256"] == files[1]["sha256"]
    write_json(out, "r2_manifest.json")
    return out


def m3_diagnostics(cfg, pop, first, C, gs, order, p_perm_g):
    rows, pred_major, pred_samp = [], np.empty(len(pop), object), np.empty(len(pop), object)
    rng = np.random.default_rng(cfg["seed"])
    glob = pd.Series(first).value_counts(normalize=True)
    for k, (tr, te) in enumerate(gs):
        ptr = pd.Series(first[tr]).value_counts(normalize=True).reindex(LABELS, fill_value=0)
        pte = pd.Series(first[te]).value_counts(normalize=True).reindex(LABELS, fill_value=0)
        maj = sorted(LABELS, key=lambda c: (-ptr[c], order.index(c)))[0]
        pred_major[te] = maj
        pred_samp[te] = rng.choice(LABELS, size=len(te), p=ptr.values / ptr.values.sum())
        rep = pd.Series(pop["reporter"].values[te]).value_counts()
        row = {"fold": k, "n_test": len(te), "share_of_reports": len(te) / len(pop), "n_reporters": len(rep),
               "largest_reporter_rows": int(rep.iloc[0]), "train_majority_class": maj,
               "train_share_of_train_majority": float(ptr[maj]), "test_share_of_train_majority": float(pte[maj]),
               "total_variation_train_vs_test": float(0.5 * np.abs(ptr - pte).sum())}
        for c in LABELS:
            row[f"test_share_{c}"] = float(pte[c])
        rows.append(row)
    write_csv(pd.DataFrame(rows), "r2_m3_folds.csv")
    hit = lambda p: float(np.mean([a in c for a, c in zip(p, C)]))
    rp = ranked(p_perm_g, LABELS, order)
    t1 = np.array([r[0] for r in rp])
    pred_dist = pd.Series(t1).value_counts(normalize=True).reindex(LABELS, fill_value=0)
    return {"train_fold_majority_top1": hit(pred_major), "train_fold_majority_kappa": cohen_kappa(first, pred_major),
            "train_fold_prior_sampled_top1": hit(pred_samp), "train_fold_prior_sampled_kappa": cohen_kappa(first, pred_samp),
            "global_majority_top1": hit(np.array([order[0]] * len(pop))),
            "global_class_shares": {c: float(glob.get(c, 0)) for c in LABELS},
            "permuted_G_top1_reproduced": hit(t1),
            "permuted_G_share_top1_equals_train_fold_majority": float(np.mean(t1 == pred_major)),
            "permuted_G_predicted_class_shares": {c: float(pred_dist[c]) for c in LABELS},
            "label_alignment_check": "out-of-fold rows are written by index te for each fold and compared with the label of the same row; p5 and round 2 use the same row order (Report Number); verified by reproducing the p5 permuted result"}


def leakage_by_train_presence(pop, cluster, folds, top1_r, top1_g, C):
    norm = pop["norm_narr"].values
    exact = np.zeros(len(pop), bool)
    near = np.zeros(len(pop), bool)
    same_rep = np.zeros(len(pop), bool)
    for k in sorted(set(folds)):
        te = folds == k
        tr_text = set(norm[~te]); tr_cl = set(cluster[~te]); tr_rep = set(pop["reporter"].values[~te])
        idx = np.where(te)[0]
        exact[idx] = [norm[i] in tr_text for i in idx]
        near[idx] = [(cluster[i] in tr_cl) and not exact[i] for i in idx]
        same_rep[idx] = [pop["reporter"].values[i] in tr_rep for i in idx]
    rows = []
    hr = np.array([t in c for t, c in zip(top1_r, C)])
    hg = np.array([t in c for t, c in zip(top1_g, C)])
    for name, m in [("exact copy in training fold", exact), ("near copy only in training fold", near),
                    ("no copy in training fold", ~exact & ~near)]:
        rows.append({"test_rows_under_R": name, "n": int(m.sum()), "share": float(m.mean()),
                     "lr_top1_R": float(hr[m].mean()), "lr_top1_G_same_rows": float(hg[m].mean()),
                     "gap_points": 100 * float(hr[m].mean() - hg[m].mean())})
    write_csv(pd.DataFrame(rows), "r2_leak_by_presence.csv")
    return rows, float(same_rep.mean())


def count_gap(cfg2, pop, p_g, order, C, first):
    cg = cfg2["count_gap"]
    need = sorted({c for v in cg["duplicate_keys"].values() for c in v if c != "normalized narrative"}
                  | set(cg["scope_fields_scanned"]) | {"Report Number", "Report Number.1", "Failure Cause Code",
                                                      "Description Of Events"})
    fr = []
    for f in sorted(os.listdir(RAW)):
        if f.endswith(".csv"):
            d = pd.read_csv(os.path.join(RAW, f), dtype=str, keep_default_na=False, usecols=lambda c: c in need)
            for c in need:
                if c not in d:
                    d[c] = ""
            fr.append(d[need])
    d = pd.concat(fr, ignore_index=True)
    d["rn"] = [report_number(a, b) for a, b in zip(d["Report Number"], d["Report Number.1"])]
    g = d.groupby("rn", sort=True).first().reset_index()
    g = g[(g["Date Of Incident"] >= "2010-01-01")]
    g["normalized narrative"] = g["Description Of Events"].map(lambda s: " ".join(str(s).split()).lower())
    g = g[g["Failure Cause Code"].str.strip() != ""]
    win = g[g["Date Of Incident"] <= "2023-12-31"]
    FR = {"n": 188672, "526": 34331, "515": 29284, "511": 24934, "517": 23496, "513": 13935, "521": 12039, "508": 11274}

    def counts(s):
        o = {"n": int(len(s))}
        codes = s["Failure Cause Code"].map(lambda x: {c.strip() for c in x.split(";")})
        for c in list(FR)[1:]:
            o[c] = int(codes.map(lambda z: c in z).sum())
        o["max_abs_gap_pct"] = max(abs(o[k] - FR[k]) / FR[k] * 100 for k in FR)
        return o
    out = {"window_2010_2023_reports_with_code_first_row": counts(win), "fr_table": FR, "duplicate_keys": {}}
    popset = set(pop["rn"])
    dupmask = {}
    for k, cols in cg["duplicate_keys"].items():
        dup = win.duplicated(cols, keep="first")
        dupall = g.duplicated(cols, keep="first")
        dupmask[k] = set(g.loc[dupall, "rn"])
        c = counts(win[~dup])
        out["duplicate_keys"][k] = {"extra_copies_2010_2023": int(dup.sum()), "after_dedup": c,
                                    "modelling_reports_flagged": int(len(dupmask[k] & popset))}
    scan = []
    for f in cg["scope_fields_scanned"]:
        for v in win[f].value_counts().index[:12]:
            for keep in (True, False):
                m = (win[f] == v) if keep else (win[f] != v)
                if m.sum() < 0.5 * len(win):
                    continue
                c = counts(win[m])
                scan.append({"field": f, "value": v, "rule": "keep" if keep else "drop", **c})
    sc = pd.DataFrame(scan).sort_values(["max_abs_gap_pct", "field", "value", "rule"]).reset_index(drop=True)
    write_csv(sc, "r2_count_gap_scan.csv")
    out["best_single_field_rule"] = sc.iloc[0].to_dict()
    # headline rule
    k1 = np.array([r in dupmask["K1"] for r in pop["rn"]])
    out["k1_share_of_modelling_population"] = float(k1.mean())
    keep = ~k1
    r = ranked(p_g, LABELS, order)
    out["headline_on_k1_dedup"] = {
        "rule": "rescore stored G predictions" if k1.mean() <= 0.02 else "retrain required",
        **agreement_row("L1_LR_grouped_K1_dedup", [x for x, m in zip(r, keep) if m], [c for c, m in zip(C, keep) if m],
                        [f for f, m in zip(first, keep) if m], LABELS)}
    write_json(out, "r2_count_gap.json")
    return out


def flag_precision(name, p, rn_index, ref, strata_n, reps, seed):
    """Single-model flag rule on reference reports in the flagged and not-flagged strata."""
    rows = []
    for _, r in ref.iterrows():
        i = rn_index.get(r["rn"])
        if i is None:
            continue
        pr = p[i]
        if not np.isfinite(pr).all() or pr.sum() == 0:
            continue
        order_i = np.argsort(-pr, kind="stable")
        top = [LABELS[j] for j in order_i]
        c = set(r["classes"].split(";"))
        flag = (top[0] not in c) and (pr[order_i[0]] >= 0.6) and not (set(top[:3]) & c)
        rows.append({"stratum": r["stratum"], "flag": flag, "not_supported": not r["supported"]})
    d = pd.DataFrame(rows)
    f = d[d["flag"]]
    k, n = int(f["not_supported"].sum()), len(f)
    lo, hi = wilson(k, n)

    def wprec(dd):
        num = den = 0.0
        for s, ns in strata_n.items():
            x = dd[dd["stratum"] == s]
            if len(x) == 0:
                continue
            w = ns / len(x)
            num += w * (x["flag"] & x["not_supported"]).sum()
            den += w * x["flag"].sum()
        return num / den if den else np.nan
    rng = np.random.default_rng(seed)
    gs = {s: d[d["stratum"] == s] for s in strata_n if (d["stratum"] == s).any()}
    bs = [wprec(pd.concat([x.iloc[rng.integers(0, len(x), len(x))] for x in gs.values()])) for _ in range(reps)]
    return {"model": name, "reference_reports_scored": len(d), "flagged": n, "flagged_not_supported": k,
            "precision": k / n if n else None, "wilson_lo": lo, "wilson_hi": hi,
            "flagged_by_stratum": d.groupby("stratum")["flag"].sum().astype(int).to_dict(),
            "weighted_precision": wprec(d), "weighted_lo": float(np.nanpercentile(bs, 2.5)),
            "weighted_hi": float(np.nanpercentile(bs, 97.5))}


def main():
    no_cache = "--no-cache" in sys.argv
    cfg, cfg2 = load_config(), load_config_r2()
    seed = cfg2["seed"]
    res = {"design_sha256": sha256_file(os.path.join(CODE, "config_r2.json"))}
    res["manifest"] = manifest()
    rep, pop = population()
    order = freq_order(pop)
    C = [set(c.split(";")) for c in pop["classes"]]
    first = np.array(pop["first_class"].tolist())
    gid, groups = pd.factorize(pop["reporter"].values, sort=True)
    ng = len(groups)
    W = boot_weights(ng, cfg2["intervals"]["reps"], seed)

    cluster, nd = build(pop, cfg2, seed)
    lo, hi = wilson(round(nd["recall_check"]["edge_recall"] * nd["recall_check"]["true_pairs"]),
                    nd["recall_check"]["true_pairs"])
    nd["recall_check"]["edge_recall_wilson"] = [lo, hi]
    res["near_duplicates"] = nd

    n = len(pop)
    gs = grouped_splits(cfg, pop["reporter"].values)
    rs = random_splits(cfg, n)
    ds = list(GroupKFold(n_splits=5, shuffle=True, random_state=cfg["seed"]).split(np.zeros(n), groups=cluster))
    # CLEAN: components of reporter groups joined through shared clusters
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    gr = sp.coo_matrix((np.ones(n), (gid, ng + cluster)), shape=(ng + cluster.max() + 1,) * 2)
    _, lab = connected_components(gr, directed=False)
    comp = lab[gid]
    largest = float(pd.Series(comp).value_counts(normalize=True).iloc[0])
    fg, fr, fd = fold_ids(gs, n), fold_ids(rs, n), fold_ids(ds, n)
    purge = np.zeros(n, bool)
    for k in range(5):
        te = fg == k
        purge[te] = np.isin(cluster[te], np.unique(cluster[~te]))
    res["clean_split"] = {"largest_component_share": largest, "fallback_used": largest > 0.5,
                          "purged_test_reports": int(purge.sum()), "purged_share": float(purge.mean())}
    reps_mask = ~pd.Series(cluster).duplicated(keep="first").values  # pop sorted by rn: first = smallest rn
    ridx = np.where(reps_mask)[0]

    # permuted narratives, identical to p5
    rng = np.random.default_rng(cfg["seed"])
    perm = pop["narrative"].values.copy()
    for mode, idx in sorted(pop.groupby("mode").indices.items()):
        perm[idx] = perm[idx][rng.permutation(len(idx))]

    cache = os.path.join(INTERIM, "r2_oof.pkl")
    key = res["design_sha256"] + sha256_file(os.path.join(CODE, "config.json"))
    P = {"key": key}
    if (not no_cache) and os.path.exists(cache) and pd.read_pickle(cache)["key"] == key:
        P = pd.read_pickle(cache)
    # R2_JOBS overrides the number of parallel folds (results do not depend on it; the first run with 2
    # parallel folds was killed for memory on the 8 GB machine, so the remaining conditions run with 1).
    nj = int(os.environ.get("R2_JOBS", cfg2["leakage_conditions"]["parallel_folds"]))
    texts = pop["narrative"].values
    sub_pop = pop.iloc[ridx]
    sr = random_splits(cfg, len(ridx))
    sg = grouped_splits(cfg, sub_pop["reporter"].values)
    P["dedup_folds_R"], P["dedup_folds_G"] = fold_ids(sr, len(ridx)), fold_ids(sg, len(ridx))
    jobs = [("R", texts, first, rs, True), ("D", texts, first, ds, True),
            ("R_dedup", sub_pop["narrative"].values, first[ridx], sr, True),
            ("G_dedup", sub_pop["narrative"].values, first[ridx], sg, True),
            ("PERM_R", perm, first, rs, False), ("PERM_G", perm, first, gs, False)]
    for name, tx, yy, sp_, cnb in jobs:
        if name in P:
            continue
        print(name, flush=True)
        P[name] = oof_parallel(cfg, tx, yy, sp_, cnb, nj)
        pd.to_pickle(P, cache)  # saved after each condition so an interrupted run resumes
    st = pd.read_pickle(os.path.join(INTERIM, "oof.pkl"))
    assert (st["rn"] == pop["rn"].values).all()
    PG = (st["p_lr"], st["p_nb"])

    # ---- M3
    res["m3"] = m3_diagnostics(cfg, pop, first, C, gs, order, P["PERM_G"][0])

    # ---- leakage table
    rows, cnts = [], {}
    def ev(tag, model, p, idx=None, folds=None, gsub=None):
        ii = np.arange(n) if idx is None else idx
        g_ = gid[ii]
        row, cnt = evaluate(f"{model}_{tag}", p, order, [C[i] for i in ii], list(first[ii]), g_, ng, W, folds)
        row.update({"condition": tag, "model": model})
        rows.append(row); cnts[(tag, model)] = cnt
    for model, j in [("LR", 0), ("CNB", 1)]:
        ev("R", model, P["R"][j], folds=fr)
        ev("G", model, PG[j], folds=fg)
        ev("D", model, P["D"][j], folds=fd)
        keep = np.where(~purge)[0]
        ev("CLEAN", model, PG[j][keep], idx=keep, folds=fg[keep])
        pidx = np.where(purge)[0]  # G test rows whose near-duplicate cluster also occurs in their training folds
        ev("G_on_purged_rows", model, PG[j][pidx], idx=pidx, folds=fg[pidx])
        ev("R_on_CLEAN_rows", model, P["R"][j][keep], idx=keep, folds=fr[keep])
        ev("R_dedup", model, P["R_dedup"][j], idx=ridx, folds=P["dedup_folds_R"])
        ev("G_dedup", model, P["G_dedup"][j], idx=ridx, folds=P["dedup_folds_G"])
    ev("PERM_R", "LR", P["PERM_R"][0], folds=fr)
    ev("PERM_G", "LR", P["PERM_G"][0], folds=fg)
    lk = pd.DataFrame(rows)
    write_csv(lk, "r2_leakage.csv")
    contrasts = []
    for model in ["LR", "CNB"]:
        contrasts.append(paired(f"{model} R minus G", cnts[("R", model)], cnts[("G", model)], W))
        contrasts.append(paired(f"{model} D minus G", cnts[("D", model)], cnts[("G", model)], W))
        contrasts.append(paired(f"{model} R minus D", cnts[("R", model)], cnts[("D", model)], W))
        # (A "G minus CLEAN" contrast on the same rows is zero by construction under the purge fallback, because
        # CLEAN is G scored on the unpurged rows; it was removed. G_on_purged_rows vs CLEAN compares row sets.)
        contrasts.append(paired(f"{model} R minus CLEAN (same rows)", cnts[("R_on_CLEAN_rows", model)],
                                cnts[("CLEAN", model)], W))
        contrasts.append(paired(f"{model} R_dedup minus G_dedup", cnts[("R_dedup", model)], cnts[("G_dedup", model)], W))
    write_csv(pd.DataFrame(contrasts), "r2_leakage_contrasts.csv")
    res["leakage"] = {r["predictor"]: {k: r[k] for k in ["n", "top1_any_match", "top1_lo", "top1_hi", "macro_f1_first_listed",
                                                         "macro_f1_lo", "macro_f1_hi", "top3_any_match", "kappa_first_listed",
                                                         "fold_top1_sd"]} for r in rows}
    res["leakage_contrasts"] = contrasts
    top1 = lambda p: [x[0] for x in ranked(p, LABELS, order)]
    pres, same_rep = leakage_by_train_presence(pop, cluster, fr, top1(P["R"][0]), top1(PG[0]), C)
    res["leak_by_presence_R"] = pres
    res["R_test_rows_with_same_reporter_in_training"] = same_rep

    # ---- count gap (M5)
    res["count_gap"] = count_gap(cfg2, pop, PG[0], order, C, first)

    # ---- transformer comparison (needs r2_transformer.py output)
    tp = os.path.join(INTERIM, "r2_transformer.pkl")
    if os.path.exists(tp):
        res["transformer"] = transformer_section(pd.read_pickle(tp), pop, order, C, first, gid, ng, W, PG, P, cfg2)
    else:
        res["transformer"] = "NOT RUN (data/interim/r2_transformer.pkl missing)"
    write_json(res, "round2.json")
    print(json.dumps({k: res[k] for k in ["clean_split", "m3"]}, indent=1, default=str))
    print(lk[["predictor", "n", "top1_any_match", "top1_lo", "top1_hi", "macro_f1_first_listed"]].to_string())


def group_subset(cnts, model, PG, mask, order, C, first, gid, ng):
    j = 0 if model == "LR" else 1
    idx = np.where(mask)[0]
    top1 = [x[0] for x in ranked(PG[j][idx], LABELS, order)]
    return group_counts(top1, [C[i] for i in idx], list(first[idx]), gid[idx], ng)


def transformer_section(T, pop, order, C, first, gid, ng, W, PG, P, cfg2):
    assert T["key"] == design_key()
    rn_index = {r: i for i, r in enumerate(pop["rn"].values)}
    ka = pd.read_csv(os.path.join(PACKET_DIR, "key_pass_a.csv"), dtype=str, keep_default_na=False)
    va = pd.read_csv(os.path.join(RESULTS, "ref_pass_a.csv"), dtype=str, keep_default_na=False)
    ref = ka.merge(va, on="sample_id")
    ref["supported"] = [supported(r, set(r["classes"].split(";"))) for _, r in ref.iterrows()]
    ref = ref[ref["stratum"].isin(["flagged", "not_flagged"])]
    strata_n = {k: v for k, v in json.load(open(os.path.join(RESULTS, "p6_summary.json")))["strata_population"].items()
                if k in ("flagged", "not_flagged")}
    out = {"settings": T["settings"], "runtime_seconds": T["runtime_seconds"], "rows": [], "contrasts": [],
           "flag_precision": []}
    cn = {}
    for split in ["R", "G"]:
        e = T[split]
        idx = e["eval_idx"]
        full = (P["R"][0] if split == "R" else PG[0])[idx]
        for model, p in [("distilroberta", e["p_tf"]), ("LR_same_subsample", e["p_lr_sub"]), ("LR_full_data", full)]:
            row, cnt = evaluate(f"{model}_{split}", p, order, [C[i] for i in idx], list(first[idx]), gid[idx], ng, W,
                                e["eval_fold"])
            row.update({"split": split, "model": model})
            out["rows"].append(row); cn[(split, model)] = cnt
        p_all = np.full((len(pop), K), np.nan); p_all[idx] = e["p_tf"]
        out["flag_precision"].append(flag_precision(f"distilroberta_{split}", p_all, rn_index, ref, strata_n, 1000, cfg2["seed"]))
        p_all = np.full((len(pop), K), np.nan); p_all[idx] = e["p_lr_sub"]
        out["flag_precision"].append(flag_precision(f"LR_same_subsample_{split}", p_all, rn_index, ref, strata_n, 1000, cfg2["seed"]))
    out["flag_precision"].append(flag_precision("LR_full_data_G", PG[0], rn_index, ref, strata_n, 1000, cfg2["seed"]))
    for split in ["R", "G"]:
        out["contrasts"].append(paired(f"distilroberta minus LR_same_subsample ({split})", cn[(split, "distilroberta")],
                                       cn[(split, "LR_same_subsample")], W))
        out["contrasts"].append(paired(f"distilroberta minus LR_full_data ({split})", cn[(split, "distilroberta")],
                                       cn[(split, "LR_full_data")], W))
    out["contrasts"].append(paired("distilroberta R minus G (different eval rows; unpaired groups)",
                                   cn[("R", "distilroberta")], cn[("G", "distilroberta")], W))
    write_csv(pd.DataFrame(out["rows"]), "r2_transformer.csv")
    write_csv(pd.DataFrame(out["flag_precision"]).drop(columns=["flagged_by_stratum"]), "r2_flag_precision.csv")
    return out


if __name__ == "__main__":
    main()
