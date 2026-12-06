"""P1: one record per Report Number; code sets; funnel; no-code share by Report Type."""
import os

import pandas as pd

from common import (INTERIM, class_set, load_rows, narrative_subclass, norm_reporter, norm_text,
                    split_codes, write_csv, write_json)


def collapse(rows):
    """Collapse package-line rows to one record per Report Number.

    Rules (unit-tested): rows ordered by (file_month, row_in_file); narrative = longest
    non-blank narrative (first on ties); codes = union of split codes in row order;
    first_code = first code of the first row with a non-blank code; categorical fields
    from the first row; what/how failed = distinct non-blank descriptions joined by ' ; '.
    """
    rows = rows.sort_values(["rn", "file_month", "row_in_file"], kind="mergesort")
    cnt = rows["rn"].map(rows["rn"].value_counts())
    s = rows[cnt == 1]
    single = pd.DataFrame({
        "rn": s["rn"].values, "n_rows": 1, "narrative_conflict": False,
        "narrative": s["Description Of Events"].values,
        "codes": [";".join(split_codes(c)) for c in s["Failure Cause Code"]],
        "first_code": [(split_codes(c) or [""])[0] for c in s["Failure Cause Code"]],
        "report_type": s["Report Type"].values, "source": s["Report Submission Source"].values,
        "mode": s["Mode Of Transportation"].values, "date": s["Date Of Incident"].values,
        "year": s["Date Of Incident"].str[:4].astype(int).values,
        "reporter": [norm_reporter(x) for x in s["Carrier Reporter Name"]],
        "what_how": [a.strip() + " || " + b.strip() for a, b in
                     zip(s["What Failed Description"], s["How Failed Description"])],
    })
    out = []
    for rn, g in rows[cnt > 1].groupby("rn", sort=True):
        narrs = g["Description Of Events"].tolist()
        best = max(range(len(narrs)), key=lambda i: (len(narrs[i].strip()), -i))
        codes = []
        first = ""
        for cell in g["Failure Cause Code"]:
            cs = split_codes(cell)
            if cs and not first:
                first = cs[0]
            for c in cs:
                if c not in codes:
                    codes.append(c)
        f0 = g.iloc[0]

        def uniq(col):
            v = []
            for x in g[col]:
                x = x.strip()
                if x and x not in v:
                    v.append(x)
            return " ; ".join(v)
        out.append({
            "rn": rn, "n_rows": len(g),
            "narrative_conflict": len(set(norm_text(x) for x in narrs)) > 1,
            "narrative": narrs[best],
            "codes": ";".join(codes), "first_code": first,
            "report_type": f0["Report Type"], "source": f0["Report Submission Source"],
            "mode": f0["Mode Of Transportation"], "date": f0["Date Of Incident"],
            "year": int(str(f0["Date Of Incident"])[:4]),
            "reporter": norm_reporter(f0["Carrier Reporter Name"]),
            "what_how": uniq("What Failed Description") + " || " + uniq("How Failed Description"),
        })
    res = pd.concat([single, pd.DataFrame(out, columns=single.columns)], ignore_index=True)
    return res.sort_values("rn", kind="mergesort").reset_index(drop=True)


def main():
    d = load_rows()
    rep = collapse(d)
    rep = rep[rep["date"] >= "2010-01-01"].reset_index(drop=True)
    rep["has_code"] = rep["codes"] != ""
    rep["classes"] = [";".join(class_set(c.split(";"))) if c else "" for c in rep["codes"]]
    rep["first_class"] = [class_set([c])[0] if c else "" for c in rep["first_code"]]
    rep["sub"] = [narrative_subclass(x) for x in rep["narrative"]]
    rep["norm_narr"] = [norm_text(x) for x in rep["narrative"]]
    os.makedirs(INTERIM, exist_ok=True)
    rep.to_pickle(os.path.join(INTERIM, "reports.pkl"))

    multi = rep[rep["n_rows"] > 1]
    conflict_share = float(multi["narrative_conflict"].mean()) if len(multi) else 0.0
    funnel = [
        ("rows_in_snapshot", len(d)),
        ("reports_2010_on", len(rep)),
        ("multi_row_reports", len(multi)),
        ("reports_with_cause_code", int(rep["has_code"].sum())),
        ("reports_with_candidate_narrative", int((rep["sub"] == "candidate").sum())),
        ("reports_with_code_and_candidate", int((rep["has_code"] & (rep["sub"] == "candidate")).sum())),
    ]
    write_csv(pd.DataFrame(funnel, columns=["step", "n"]), "p1_funnel.csv")
    t = rep.groupby("report_type").agg(reports=("rn", "size"), no_code=("has_code", lambda s: int((~s).sum())))
    t["no_code_share"] = t["no_code"] / t["reports"]
    write_csv(t.reset_index(), "p1_no_code_by_report_type.csv")
    stop = conflict_share > 0.05
    write_json({"multi_row_reports": len(multi), "narrative_conflict_share_multi_row": round(conflict_share, 6),
                "conflict_rule": "longest narrative kept", "stop_rule_fired": stop,
                "no_initial_supplemental_field": "Report Type holds incident category only; the snapshot "
                "carries one version per Report Number, so no initial/supplemental rule is applied"},
               "p1_summary.json")
    print(funnel, conflict_share)


if __name__ == "__main__":
    main()
