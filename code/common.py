"""Shared helpers for the topic 21 pipeline (hazmat narrative vs coded failure cause)."""
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
INTERIM = os.path.join(ROOT, "data", "interim")
RESULTS = os.path.join(ROOT, "results")
CODE = os.path.join(ROOT, "code")

COLS = [
    "Report Number", "Report Number.1", "Report Type", "Report Submission Source",
    "Mode Of Transportation", "Failure Cause Code", "Failure Cause Description",
    "What Failed Description", "How Failed Description", "Description Of Events",
    "Date Of Incident", "Multiple Rows Per Incident", "Carrier Reporter Name",
]
NINE_FIELDS = [
    "Report Number", "Report Type", "Report Submission Source", "Mode Of Transportation",
    "Failure Cause Code", "Failure Cause Description", "What Failed Description",
    "How Failed Description", "Description Of Events",
]
HEAD = ["526", "515", "511", "517", "513", "521", "508", "516"]  # frozen before modelling
OTHER = "OTHER"
CLASSES = HEAD + [OTHER]

_RN = re.compile(r">\s*([^<]+?)\s*<")
_WS = re.compile(r"\s+")
_ATTACH = re.compile(r"^attachment name\s*:.*\.[a-z0-9]{2,5}$")
_SUFFIX = re.compile(r"\b(inc|llc|corp|corporation|co|company|ltd|lp|l p|incorporated)\b")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def report_number(cell, cell2=""):
    for c in (cell, cell2):
        c = "" if c is None or (isinstance(c, float) and np.isnan(c)) else str(c)
        if not c.strip():
            continue
        m = _RN.search(c)
        return m.group(1).strip() if m else c.strip()
    return ""


def norm_text(s):
    """Whitespace and case normalization used for shared-verbatim detection."""
    return _WS.sub(" ", str(s)).strip().lower()


def n_words(s):
    return sum(1 for t in str(s).split() if re.search(r"[A-Za-z0-9]", t))


def narrative_subclass(s):
    """Exclusive RQ1 sub-class (shared-verbatim is assigned later, needs the corpus)."""
    t = norm_text(s)
    if t == "":
        return "empty"
    if _ATTACH.match(t):
        return "attachment_only"
    if n_words(t) < 10:
        return "under_10_words"
    return "candidate"


def split_codes(cell):
    """Split a cause-code cell on ';', strip, drop blanks, keep first-seen order, de-duplicate."""
    out = []
    for c in str(cell).split(";"):
        c = c.strip()
        if c and c not in out:
            out.append(c)
    return out


def code_class(code, merge_517_521=False):
    if merge_517_521 and code in ("517", "521"):
        return "517+521"
    return code if code in HEAD else OTHER


def class_set(codes, merge_517_521=False):
    out = []
    for c in codes:
        k = code_class(c, merge_517_521)
        if k not in out:
            out.append(k)
    return out


def norm_reporter(s):
    t = re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
    t = _SUFFIX.sub(" ", t)
    return _WS.sub(" ", t).strip()


def load_rows(cache=True):
    os.makedirs(INTERIM, exist_ok=True)
    p = os.path.join(INTERIM, "rows.pkl")
    if cache and os.path.exists(p):
        return pd.read_pickle(p)
    frames = []
    for f in sorted(os.listdir(RAW)):
        if not f.endswith(".csv"):
            continue
        d = pd.read_csv(os.path.join(RAW, f), dtype=str, keep_default_na=False,
                        usecols=lambda c: c in COLS)
        for c in COLS:
            if c not in d:
                d[c] = ""
        d["file_month"] = f[:-4]
        d["row_in_file"] = np.arange(len(d))
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["rn"] = [report_number(a, b) for a, b in zip(d["Report Number"], d["Report Number.1"])]
    d.to_pickle(p)
    return d


def write_csv(df, name, **kw):
    os.makedirs(RESULTS, exist_ok=True)
    df.to_csv(os.path.join(RESULTS, name), index=False, lineterminator="\n",
              float_format="%.6f", **kw)


def write_json(obj, name):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=_jdefault)
        f.write("\n")


def _jdefault(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return round(float(o), 6)
    raise TypeError(type(o))


def r6(x):
    return None if x is None else round(float(x), 6)


def load_config():
    with open(os.path.join(CODE, "config.json")) as f:
        return json.load(f)
