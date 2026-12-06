"""P4: freeze L0, majority and stratified-random references, leak check, uninformative stratum packet."""
import json
import os
import re

import numpy as np
import pandas as pd

from common import CLASSES, CODE, INTERIM, RESULTS, load_config, load_rows, sha256_file, write_csv, write_json
from metrics import agreement_row, seeded_sample
from packets import PACKET_DIR, build_packet, class_list, write_with_sha


def population():
    rep = pd.read_pickle(os.path.join(INTERIM, "reports.pkl"))
    pop = rep[rep["has_code"] & (rep["sub"] == "candidate")].reset_index(drop=True)
    return rep, pop


def freq_order(pop):
    vc = pop["first_class"].value_counts()
    return sorted(CLASSES, key=lambda c: (-int(vc.get(c, 0)), c))


def l0_rank(texts, rules, order):
    comp = {c: [re.compile(p) for p in pats] for c, pats in rules["classes"].items()}
    pos = {c: i for i, c in enumerate(order)}
    out = []
    for t in texts:
        t = str(t).lower()
        score = {c: sum(1 for p in ps if p.search(t)) for c, ps in comp.items()}
        out.append(sorted(CLASSES, key=lambda c: (-score.get(c, 0), pos[c])))
    return out


def code_descriptions():
    rows = load_rows()
    one = rows[~rows["Failure Cause Code"].str.contains(";") & rows["Failure Cause Code"].str.match(r"^5\d\d$")]
    d = one.groupby("Failure Cause Code")["Failure Cause Description"].agg(lambda s: s.value_counts().index[0])
    return {k: v for k, v in d.items() if v.strip()}


def main():
    cfg = load_config()
    rp = os.path.join(CODE, "l0_rules.json")
    rules = json.load(open(rp))
    rep, pop = population()
    order = freq_order(pop)
    classes = [set(c.split(";")) for c in pop["classes"]]
    first = pop["first_class"].tolist()

    rows = []
    rows.append(agreement_row("majority", [order] * len(pop), classes, first, CLASSES))
    rng = np.random.default_rng(cfg["seed"])
    p = pop["first_class"].value_counts(normalize=True).reindex(CLASSES, fill_value=0).values
    rnd = [list(rng.choice(CLASSES, size=len(CLASSES), replace=False, p=p)) for _ in range(len(pop))]
    rows.append(agreement_row("stratified_random", rnd, classes, first, CLASSES))
    l0 = l0_rank(pop["narrative"], rules, order)
    rows.append(agreement_row("L0_keyword", l0, classes, first, CLASSES))
    any_hit = [bool(re.search("|".join(sum(rules["classes"].values(), [])), str(t).lower())) for t in pop["narrative"]]

    desc = code_descriptions()
    leak_strings = sorted({v.lower() for v in desc.values()})
    leak = np.array([any(s in str(t).lower() for s in leak_strings) for t in pop["narrative"]])
    rows.append(agreement_row("L0_keyword_no_leak", [r for r, k in zip(l0, leak) if not k],
                              [c for c, k in zip(classes, leak) if not k],
                              [f for f, k in zip(first, leak) if not k], CLASSES))
    rows.append(agreement_row("majority_no_leak", [order] * int((~leak).sum()),
                              [c for c, k in zip(classes, leak) if not k],
                              [f for f, k in zip(first, leak) if not k], CLASSES))
    write_csv(pd.DataFrame(rows), "baselines.csv")
    pd.DataFrame({"rn": pop["rn"], "leak": leak}).to_pickle(os.path.join(INTERIM, "leak.pkl"))
    pd.DataFrame({"rn": pop["rn"], "l0_top3": [";".join(r[:3]) for r in l0]}).to_pickle(os.path.join(INTERIM, "l0.pkl"))

    write_json({"l0_rules_sha256": sha256_file(rp), "frozen_before_any_model": True,
                "class_frequency_order": order, "l0_any_pattern_match_share": float(np.mean(any_hit)),
                "leak_strings": len(leak_strings), "leak_share": float(leak.mean()),
                "population_n": len(pop)}, "l0_freeze.json")

    os.makedirs(PACKET_DIR, exist_ok=True)
    cl = class_list(desc)
    cl.to_csv(os.path.join(PACKET_DIR, "class_list.csv"), index=False, lineterminator="\n")
    unin = rep[rep["has_code"] & (rep["sub"] != "candidate")]
    s = seeded_sample(unin, cfg["reference_sample"]["uninformative"], cfg["reference_sample"]["seed_uninformative"])
    s = s.assign(stratum="uninformative")[["rn", "narrative", "stratum", "classes", "mode", "source", "sub"]]
    s.to_pickle(os.path.join(INTERIM, "stratum_uninformative.pkl"))
    write_json({"uninformative_population": len(unin), "drawn": len(s),
                "by_subclass": s["sub"].value_counts().to_dict()}, "p4_uninformative_stratum.json")
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
