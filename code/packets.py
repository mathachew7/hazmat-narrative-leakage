"""Blind packet builder and unblinding (reference sample)."""
import os

import numpy as np
import pandas as pd

from common import CLASSES, HEAD, RESULTS, sha256_file

PACKET_DIR = os.path.join(RESULTS, "packets")
VERDICT_COLS = ["sample_id", "class_1", "class_2", "cannot_tell", "rater_id"]


def class_list(desc):
    """desc: dict code -> description. OTHER lists every non-head 501-538 description."""
    rows = [{"class": c, "description": desc.get(c, "")} for c in HEAD]
    others = sorted(f"{k} {v}" for k, v in desc.items() if k not in HEAD and k.startswith("5"))
    rows.append({"class": "OTHER", "description": "Any other cause: " + "; ".join(others)})
    return pd.DataFrame(rows)


def build_packet(sample, seed, prefix):
    """sample: rows with rn, narrative, stratum. Returns (packet, key); packet holds no code,
    no model output, no report number and no stratum."""
    s = sample.sort_values("rn", kind="mergesort").reset_index(drop=True)
    order = np.random.default_rng(seed).permutation(len(s))
    s = s.iloc[order].reset_index(drop=True)
    s["sample_id"] = [f"{prefix}{i + 1:03d}" for i in range(len(s))]
    packet = s[["sample_id", "narrative"]].copy()
    key = s.drop(columns=["narrative"]).copy()
    return packet, key


def verdict_template(packet):
    t = pd.DataFrame({"sample_id": packet["sample_id"]})
    for c in VERDICT_COLS[1:]:
        t[c] = ""
    return t


def picked_classes(verdict, merge=False):
    if str(verdict.get("cannot_tell", "")).strip().lower() in ("1", "y", "yes", "true"):
        return set()
    picked = {str(verdict.get(c, "")).strip() for c in ("class_1", "class_2")} - {"", "nan"}
    bad = picked - set(CLASSES)
    if bad:
        raise ValueError(f"unknown class in verdict: {bad}")
    if merge:
        picked = {"517+521" if p in ("517", "521") else p for p in picked}
    return picked


def supported(verdict, coded, merge=False):
    """verdict row -> True if any picked class is in the coded class set; cannot tell -> False."""
    return bool(picked_classes(verdict, merge) & set(coded))


def write_with_sha(df, path):
    df.to_csv(path, index=False, lineterminator="\n")
    return sha256_file(path)
