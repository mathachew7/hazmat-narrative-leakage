"""P6: frozen C7 flag rule, sensitivity thresholds, merged run, S4, reference-sample draw and blind packets."""
import os

import numpy as np
import pandas as pd

from common import CLASSES, INTERIM, load_config, write_csv, write_json
from metrics import seeded_sample
from p4_baselines import freq_order, population
from p5_models import merge_cls, ranked
from packets import PACKET_DIR, build_packet, verdict_template, write_with_sha


def contradicted(p_lr, p_nb, csets, labels, thr, order):
    """C7: both models rank the same class outside C first; mean prob of it >= thr; no class of C
    in the top 3 of the mean probability. Returns (flag bool array, predicted class list, mean prob)."""
    mean = (p_lr + p_nb) / 2.0
    r_lr = ranked(p_lr, labels, order)
    r_nb = ranked(p_nb, labels, order)
    r_mean = ranked(mean, labels, order)
    flag, pred, prob = [], [], []
    for i, c in enumerate(csets):
        a, b = r_lr[i][0], r_nb[i][0]
        pm = float(mean[i, labels.index(a)])
        f = (a == b) and (a not in c) and pm >= thr and not (set(r_mean[i][:3]) & c)
        flag.append(f)
        pred.append(a)
        prob.append(pm)
    return np.array(flag), pred, np.array(prob)


def main():
    cfg = load_config()
    rep, pop = population()
    store = pd.read_pickle(os.path.join(INTERIM, "oof.pkl"))
    assert list(store["rn"]) == list(pop["rn"])
    order = freq_order(pop)
    C = [set(c.split(";")) for c in pop["classes"]]
    thr = cfg["flag_rule"]["threshold"]
    mlabels = store["mlabels"]
    morder = []
    for c in order:
        if merge_cls(c) not in morder:
            morder.append(merge_cls(c))
    Cm = [{merge_cls(x) for x in c} for c in C]

    summ = []
    main_flag = None
    for name, pl, pn, lab, od, cs in [("nine_classes", store["p_lr"], store["p_nb"], CLASSES, order, C),
                                      ("merged_517_521", store["pm_lr"], store["pm_nb"], mlabels, morder, Cm)]:
        for t in sorted(set([thr] + cfg["flag_rule"]["sensitivity_thresholds"])):
            f, pred, prob = contradicted(pl, pn, cs, lab, t, od)
            summ.append({"label_space": name, "threshold": t, "role": "frozen" if t == thr else "sensitivity",
                         "population": len(pop), "contradicted": int(f.sum()), "share": float(f.mean())})
            if name == "nine_classes" and t == thr:
                main_flag, main_pred, main_prob = f, pred, prob
    write_csv(pd.DataFrame(summ), "flags_summary.csv")

    pop = pop.assign(flag=np.where(main_flag, "contradicted", "none"), predicted=main_pred, mean_prob=main_prob)
    unin = rep[rep["has_code"] & (rep["sub"] != "candidate")].assign(flag="uninformative", predicted="", mean_prob=np.nan)
    allf = pd.concat([pop, unin], ignore_index=True).sort_values("rn", kind="mergesort")
    write_csv(allf[["rn", "year", "mode", "source", "classes", "first_class", "flag", "predicted", "mean_prob"]],
              "flags.csv")
    for col in ["first_class", "predicted", "mode", "source", "year"]:
        g = pop.groupby(col)["flag"].agg(n="size", contradicted=lambda s: int((s == "contradicted").sum()))
        g["share"] = g["contradicted"] / g["n"]
        write_csv(g.reset_index(), f"flags_by_{col}.csv")

    fl = pop[pop["flag"] == "contradicted"]
    flow = [(p in ("517", "521")) and (({"517", "521"} - {p}) & set(c.split(";")) != set())
            for p, c in zip(fl["predicted"], fl["classes"])]
    s4_share = float(np.mean(flow)) if len(fl) else float("nan")
    fm = pd.crosstab(fl["first_class"], fl["predicted"]).stack().rename("n").reset_index()
    write_csv(fm[fm["n"] > 0].sort_values(["n", "first_class", "predicted"], ascending=[False, True, True]),
              "flags_flows.csv")

    # reference sample (C4): 150 flagged, 100 not flagged, 50 uninformative (drawn at P4)
    rs = cfg["reference_sample"]
    n_flag = len(fl)
    take_flag = min(rs["flagged"], n_flag)
    note = "as planned"
    n_not = rs["not_flagged"]
    if n_flag < rs["flagged"]:
        n_not += rs["flagged"] - n_flag
        note = f"only {n_flag} contradicted flags; all taken; not-flagged stratum filled to {n_not}"
    rq3_withdrawn = n_flag < 50
    cols = ["rn", "narrative", "classes", "mode", "source", "sub"]
    sf = seeded_sample(fl[cols], take_flag, rs["seed_flagged"]).assign(stratum="flagged")
    sn = seeded_sample(pop[pop["flag"] == "none"][cols], n_not, rs["seed_not_flagged"]).assign(stratum="not_flagged")
    su = pd.read_pickle(os.path.join(INTERIM, "stratum_uninformative.pkl"))
    sample = pd.concat([sf, sn, su[cols + ["stratum"]]], ignore_index=True)
    os.makedirs(PACKET_DIR, exist_ok=True)
    pa, ka = build_packet(sample, rs["seed_packet_order"], "A")
    sha_pa = write_with_sha(pa, os.path.join(PACKET_DIR, "packet_pass_a.csv"))
    write_with_sha(ka, os.path.join(PACKET_DIR, "key_pass_a.csv"))
    write_with_sha(verdict_template(pa), os.path.join(PACKET_DIR, "verdicts_pass_a_TEMPLATE.csv"))
    sub_b = seeded_sample(ka[["sample_id", "rn"]], rs["pass_b"], rs["seed_pass_b"], key="sample_id")
    sb = sample[sample["rn"].isin(sub_b["rn"])]
    pb, kb = build_packet(sb, rs["seed_packet_order"] + 1, "B")
    kb = kb.merge(ka[["rn", "sample_id"]].rename(columns={"sample_id": "sample_id_a"}), on="rn")
    sha_pb = write_with_sha(pb, os.path.join(PACKET_DIR, "packet_pass_b.csv"))
    write_with_sha(kb, os.path.join(PACKET_DIR, "key_pass_b.csv"))
    write_with_sha(verdict_template(pb), os.path.join(PACKET_DIR, "verdicts_pass_b_TEMPLATE.csv"))

    strata_n = {"flagged": n_flag, "not_flagged": int((pop["flag"] == "none").sum()), "uninformative": len(unin)}
    write_json({"frozen_threshold": thr, "contradicted": n_flag, "population": len(pop),
                "s4_share_517_521_flows": s4_share,
                "s4_headline_is_code_overlap": bool(s4_share >= cfg["criteria"]["S4"]["share_517_521_flows"]),
                "sample_note": note, "rq3_withdrawn_too_few_flags": rq3_withdrawn,
                "strata_population": strata_n,
                "sample_by_stratum": sample["stratum"].value_counts().to_dict(),
                "packet_pass_a_sha256": sha_pa, "packet_pass_b_sha256": sha_pb,
                "pass_b_by_stratum": kb["stratum"].value_counts().to_dict()}, "p6_summary.json")
    print(pd.DataFrame(summ).to_string(), s4_share, note)


if __name__ == "__main__":
    main()
