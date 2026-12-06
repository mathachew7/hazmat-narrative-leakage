"""P3: RQ1 narrative-sufficiency census and gate G0."""
import os
import sys

import pandas as pd

from common import INTERIM, write_csv, write_json

SUBS = ["empty", "attachment_only", "under_10_words", "candidate_shared", "candidate_unique"]


def add_shared(rep):
    cand = rep["sub"] == "candidate"
    counts = rep.loc[cand, "norm_narr"].value_counts()
    shared = cand & rep["norm_narr"].map(counts).fillna(0).gt(1)
    rep["shared"] = shared
    rep["sub5"] = rep["sub"].where(~cand, "candidate_unique")
    rep.loc[shared, "sub5"] = "candidate_shared"
    return rep


def table(rep, by):
    g = rep.groupby(by)["sub5"].value_counts().unstack(fill_value=0).reindex(columns=SUBS, fill_value=0)
    g.insert(0, "reports", g.sum(axis=1))
    for s in SUBS:
        g[s + "_share"] = g[s] / g["reports"]
    g["uninformative_share"] = (g["empty"] + g["attachment_only"] + g["under_10_words"]) / g["reports"]
    return g.reset_index()


def main():
    rep = add_shared(pd.read_pickle(os.path.join(INTERIM, "reports.pkl")))
    rep["all"] = "all"
    rep.to_pickle(os.path.join(INTERIM, "reports.pkl"))
    coded = rep[rep["has_code"]]
    write_csv(table(rep, "all"), "rq1_overall.csv")
    write_csv(table(coded, "all"), "rq1_overall_coded.csv")
    write_csv(table(rep, "mode"), "rq1_by_mode.csv")
    write_csv(table(rep, "year"), "rq1_by_year.csv")
    write_csv(table(rep, "source"), "rq1_by_source.csv")
    write_csv(table(rep, ["year", "source"]), "rq1_by_year_source.csv")

    cand = rep[rep["sub"] == "candidate"]
    n_code_cand = int((rep["has_code"] & (rep["sub"] == "candidate")).sum())
    shared_share = float(cand["shared"].mean())
    shared_share_coded = float(cand.loc[cand["has_code"], "shared"].mean())
    rep_nonblank = float((rep["reporter"] != "").mean())
    g0 = {
        "reports_with_code_and_candidate": n_code_cand,
        "threshold_reports": 50000,
        "candidate_narratives": int(len(cand)),
        "shared_verbatim_share_of_candidates": round(shared_share, 6),
        "shared_verbatim_share_of_coded_candidates": round(shared_share_coded, 6),
        "threshold_shared_share": 0.5,
        "binding_population": "all candidate narratives from 2010 on (GATE 5.4 clarification 1 wording)",
        "pass": bool(n_code_cand >= 50000 and shared_share < 0.5),
        "reporter_field": "Carrier Reporter Name, normalized (lowercase, punctuation and company suffixes removed)",
        "reporter_field_nonblank_share": round(rep_nonblank, 6),
        "reporter_groups_in_coded_candidates": int(rep.loc[rep["has_code"] & (rep["sub"] == "candidate"), "reporter"].nunique()),
    }
    write_json(g0, "g0.json")
    print(g0)
    if not g0["pass"]:
        print("STOP: G0 failed", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
