"""P2: reconcile 2010-2023 cause-code counts against the table on 91 FR 59839."""
import os

import pandas as pd

from common import INTERIM, load_rows, split_codes, write_csv, write_json

# 91 FR 59839 table values as transcribed from the notice; n and top 7 only.
FR_N = 188672
FR_TOP7 = {"526": 34331, "515": 29284, "511": 24934, "517": 23496, "513": 13935, "521": 12039, "508": 11274}


def main():
    rep = pd.read_pickle(os.path.join(INTERIM, "reports.pkl"))
    r = rep[(rep["year"] >= 2010) & (rep["year"] <= 2023) & rep["has_code"]]
    rows = load_rows()
    rows = rows[(rows["Date Of Incident"] >= "2010-01-01") & (rows["Date Of Incident"] <= "2023-12-31")]
    inst = pd.Series([c for cell in rows["Failure Cause Code"] for c in
                      [x.strip() for x in str(cell).split(";")] if c])
    readings = {
        "A_distinct_reports_with_code": (len(r), pd.Series([c for cs in r["codes"] for c in cs.split(";")]).value_counts()),
        "B_code_instances_all_rows": (len(inst), inst.value_counts()),
        "C_first_listed_code": (len(r), r["first_code"].value_counts()),
    }
    out = []
    for name, (n, vc) in readings.items():
        out.append({"reading": name, "item": "n", "fr": FR_N, "ours": n,
                    "gap_pct": 100.0 * (n - FR_N) / FR_N})
        for code, v in FR_TOP7.items():
            o = int(vc.get(code, 0))
            out.append({"reading": name, "item": code, "fr": v, "ours": o, "gap_pct": 100.0 * (o - v) / v})
    df = pd.DataFrame(out)
    write_csv(df, "p2_reconcile.csv")
    best = df.assign(a=df["gap_pct"].abs()).groupby("reading")["a"].max().sort_values()
    write_json({"best_reading_by_max_abs_gap": best.index[0], "max_abs_gap_pct_by_reading":
                {k: round(float(v), 4) for k, v in best.items()},
                "gap_over_2pct_under_best": bool(best.iloc[0] > 2.0),
                "note": "FR table values: n and the seven codes transcribed from 91 FR 59839."},
               "p2_summary.json")
    print(df.to_string())


if __name__ == "__main__":
    main()
