"""P0: per-file checksums, row and column counts, field check, reproduction of the first data check counts."""
import os
import sys

import pandas as pd

from common import NINE_FIELDS, RAW, load_rows, sha256_file, write_csv, write_json

rows = []
missing = {}
for f in sorted(os.listdir(RAW)):
    if not f.endswith(".csv"):
        continue
    p = os.path.join(RAW, f)
    hdr = pd.read_csv(p, nrows=0).columns.tolist()
    n = sum(1 for _ in open(p, "rb"))  # physical lines, informational only
    miss = [c for c in NINE_FIELDS if c not in hdr]
    if miss:
        missing[f] = miss
    rows.append({"file": f, "sha256": sha256_file(p), "bytes": os.path.getsize(p),
                 "n_columns": len(hdr), "missing_named_fields": ";".join(miss)})
files = pd.DataFrame(rows)

d = load_rows()
per = d.groupby("file_month").agg(rows=("rn", "size"),
                                  blank_cause_code=("Failure Cause Code", lambda s: int((s.str.strip() == "").sum())))
files["file_month"] = files["file"].str[:-4]
files = files.merge(per, left_on="file_month", right_index=True, how="left")
write_csv(files[["file", "sha256", "bytes", "n_columns", "rows", "blank_cause_code", "missing_named_fields"]],
          "p0_files.csv")

chk = []
for m, er, eb in [("2024-01", 1823, 350), ("2024-06", 2894, 1556), ("2025-06", 2686, 1257)]:
    r = per.loc[m]
    chk.append({"month": m, "rows_first_check": er, "rows_now": int(r["rows"]),
                "blank_first_check": eb, "blank_now": int(r["blank_cause_code"]),
                "match": bool(er == r["rows"] and eb == r["blank_cause_code"])})
write_csv(pd.DataFrame(chk), "p0_first_check.csv")
summary = {"n_files": len(files), "first_month": files["file_month"].min(),
           "last_month": files["file_month"].max(), "total_rows": int(len(d)),
           "files_missing_named_fields": missing,
           "first_check_counts_reproduced": all(c["match"] for c in chk)}
write_json(summary, "p0_summary.json")
print(summary)
if missing:
    print("STOP: named field missing", file=sys.stderr)
    sys.exit(2)
