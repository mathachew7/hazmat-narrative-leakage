"""P8: unblind reference passes; S2, S3, S4; flag precision; weighted unsupported rate; criteria.json.

Runs fully only when results/ref_pass_a.csv and results/ref_pass_b.csv exist with every row filled.
Otherwise it writes criteria.json with S2 and S3 PENDING. Verdicts are never generated here.
"""
import json
import os

import numpy as np
import pandas as pd

from common import RESULTS, load_config, sha256_file, write_csv, write_json
from metrics import cohen_kappa, wilson
from packets import PACKET_DIR, picked_classes, supported

PASS_A = os.path.join(RESULTS, "ref_pass_a.csv")
PASS_B = os.path.join(RESULTS, "ref_pass_b.csv")


def complete(path, n):
    if not os.path.exists(path):
        return False
    v = pd.read_csv(path, dtype=str, keep_default_na=False)
    filled = (v["class_1"].str.strip() != "") | (v["cannot_tell"].str.strip() != "")
    return len(v) == n and bool(filled.all())


def score(verdicts, key, merge=False):
    d = key.merge(verdicts, on="sample_id", how="inner")
    cs = [set(c.split(";")) for c in d["classes"]]
    if merge:
        cs = [{"517+521" if x in ("517", "521") else x for x in c} for c in cs]
    d["supported"] = [supported(r, c, merge) for (_, r), c in zip(d.iterrows(), cs)]
    d["cannot_tell_flag"] = [len(picked_classes(r)) == 0 for _, r in d.iterrows()]
    d["first_pick"] = [("CT" if len(picked_classes(r)) == 0 else str(r["class_1"]).strip()) for _, r in d.iterrows()]
    return d


def weighted_rate(d, strata_n, reps, seed):
    def rate(dd):
        num = sum(strata_n[s] * (1 - dd.loc[dd["stratum"] == s, "supported"].mean()) for s in strata_n
                  if (dd["stratum"] == s).any())
        den = sum(strata_n[s] for s in strata_n if (dd["stratum"] == s).any())
        return num / den
    est = rate(d)
    rng = np.random.default_rng(seed)
    groups = {s: d[d["stratum"] == s] for s in strata_n}
    boots = []
    for _ in range(reps):
        bd = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups.values() if len(g)])
        boots.append(rate(bd))
    return est, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    cfg = load_config()
    c = cfg["criteria"]
    g0 = json.load(open(os.path.join(RESULTS, "g0.json")))
    s1 = json.load(open(os.path.join(RESULTS, "s1.json")))
    p6 = json.load(open(os.path.join(RESULTS, "p6_summary.json")))
    crit = {"G0": {"pass": g0["pass"]}, "S1": {"pass": s1["pass"]},
            "S4": {"share_517_521_flows": p6["s4_share_517_521_flows"],
                   "headline_is_code_overlap": p6["s4_headline_is_code_overlap"]}}
    ka = pd.read_csv(os.path.join(PACKET_DIR, "key_pass_a.csv"), dtype=str, keep_default_na=False)
    kb = pd.read_csv(os.path.join(PACKET_DIR, "key_pass_b.csv"), dtype=str, keep_default_na=False)
    if not (complete(PASS_A, len(ka)) and complete(PASS_B, len(kb))):
        crit["S2"] = {"status": "PENDING", "reason": "reference pass A or B verdicts not present or incomplete"}
        crit["S3"] = {"status": "PENDING", "reason": "reference pass A or B verdicts not present or incomplete"}
        crit["RQ3"] = "PENDING"
        write_json(crit, "criteria.json")
        print(crit)
        return

    va = pd.read_csv(PASS_A, dtype=str, keep_default_na=False)
    vb = pd.read_csv(PASS_B, dtype=str, keep_default_na=False)
    sha = {"ref_pass_a_sha256": sha256_file(PASS_A), "ref_pass_b_sha256": sha256_file(PASS_B)}
    a = score(va, ka)
    am = score(va, ka, merge=True)
    b = score(vb, kb)
    ab = b.merge(a[["sample_id", "supported", "first_pick"]].rename(
        columns={"sample_id": "sample_id_a", "supported": "sup_a", "first_pick": "fp_a"}), on="sample_id_a")
    kappa_bin = cohen_kappa(ab["sup_a"].values, ab["supported"].values)
    kappa_first = cohen_kappa(ab["fp_a"].values, ab["first_pick"].values)
    s3_band = "pass" if kappa_bin >= c["S3"]["pass_kappa"] else (
        "merged_primary" if kappa_bin >= c["S3"]["merged_primary_kappa"] else "withdrawn")
    primary = am if s3_band == "merged_primary" else a

    rows = []
    strata_n = p6["strata_population"]
    for s in ["flagged", "not_flagged", "uninformative"]:
        d = primary[primary["stratum"] == s]
        k = int((~d["supported"]).sum())
        lo, hi = wilson(k, len(d))
        rows.append({"stratum": s, "n": len(d), "supported": int(d["supported"].sum()),
                     "not_supported": k, "cannot_tell": int(d["cannot_tell_flag"].sum()),
                     "not_supported_share": k / len(d) if len(d) else np.nan, "wilson_lo": lo, "wilson_hi": hi})
    write_csv(pd.DataFrame(rows), "rq3_strata.csv")
    fr = rows[0]
    prec, lo = fr["not_supported_share"], fr["wilson_lo"]
    s2_band = "pass" if (prec >= c["S2"]["pass_precision"] and lo >= c["S2"]["pass_wilson_lower"]) else (
        "candidate" if prec >= c["S2"]["candidate_precision"] else "fail")
    est, blo, bhi = weighted_rate(primary, strata_n, cfg["reference_sample"]["bootstrap_reps"], cfg["seed"])
    br = []
    for col in ["mode", "source"]:
        for v, d in primary.groupby(col):
            for s, dd in d.groupby("stratum"):
                k = int((~dd["supported"]).sum())
                br.append({"by": col, "value": v, "stratum": s, "n": len(dd), "not_supported": k,
                           "not_supported_share": (k / len(dd)) if len(dd) >= 30 else np.nan})
    write_csv(pd.DataFrame(br), "rq3_breakdowns.csv")
    crit["S2"] = {"flag_precision": prec, "wilson_lo": lo, "wilson_hi": fr["wilson_hi"], "band": s2_band,
                  "label_space": "merged_517_521" if primary is am else "nine_classes"}
    crit["S3"] = {"kappa_supported": kappa_bin, "kappa_first_pick": kappa_first, "n": len(ab), "band": s3_band,
                  "cannot_tell_share_a": float(a["cannot_tell_flag"].mean()),
                  "cannot_tell_share_b": float(b["cannot_tell_flag"].mean())}
    crit["RQ3"] = "withdrawn" if (s3_band == "withdrawn" or p6["rq3_withdrawn_too_few_flags"]) else "reported"
    crit["weighted_unsupported_rate"] = {"estimate": est, "boot_lo": blo, "boot_hi": bhi,
                                         "abstract_allowed": bool(s2_band == "pass" and s3_band == "pass")}
    crit["no_icmi_submission"] = bool((not g0["pass"]) or ((not s1["pass"]) and s3_band == "withdrawn"))
    crit.update(sha)
    write_json(crit, "criteria.json")
    print(crit)


if __name__ == "__main__":
    main()
