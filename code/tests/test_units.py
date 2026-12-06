import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import class_set, n_words, narrative_subclass, norm_reporter, report_number, split_codes  # noqa: E402
from metrics import cohen_kappa, macro_f1, seeded_sample, topk_any_match, wilson  # noqa: E402
from p1_reports import collapse  # noqa: E402
from p6_flags import contradicted  # noqa: E402
from packets import build_packet, supported  # noqa: E402


def test_report_number():
    assert report_number('<a href = https://x?INCIDENTID=1>E-2012030003</A>') == "E-2012030003"
    assert report_number("", "<A HREF = y>I-2020010073</A>") == "I-2020010073"
    assert report_number("X-1") == "X-1"


def test_split_codes_dedup_order():
    assert split_codes("513; 515; 515; 521; 501; 508;") == ["513", "515", "521", "501", "508"]
    assert split_codes("") == []


def test_class_set():
    assert class_set(["517", "501", "521", "539"]) == ["517", "OTHER", "521"]
    assert class_set(["517", "521"], merge_517_521=True) == ["517+521"]


def test_subclasses():
    assert narrative_subclass("   ") == "empty"
    assert narrative_subclass("attachment Name:Hazmat- Damaged Package 04302024.pdf") == "attachment_only"
    assert narrative_subclass("No comments provided.") == "under_10_words"
    assert narrative_subclass("one two three four five six seven eight nine ten") == "candidate"
    assert n_words("a - b") == 2


def test_norm_reporter():
    assert norm_reporter("FedEx Freight, Inc.") == norm_reporter("FEDEX FREIGHT INC")


def _row(rn, narr, code, i, what="", how=""):
    return {"rn": rn, "Description Of Events": narr, "Failure Cause Code": code, "file_month": "2020-01",
            "row_in_file": i, "Report Type": "A hazardous material incident", "Report Submission Source": "Web",
            "Mode Of Transportation": "Highway", "Date Of Incident": "2020-01-02", "Carrier Reporter Name": "Acme Inc",
            "What Failed Description": what, "How Failed Description": how}


def test_collapse_multi_row():
    rows = pd.DataFrame([_row("R1", "short", "", 0, "Closure"), _row("R1", "a longer narrative", "526; 508", 1, "Closure"),
                         _row("R1", "short", "508; 511", 2, "Valve"), _row("R2", "x", "515", 3)])
    r = collapse(rows).set_index("rn")
    assert r.loc["R1", "narrative"] == "a longer narrative"
    assert r.loc["R1", "codes"] == "526;508;511"
    assert r.loc["R1", "first_code"] == "526"
    assert bool(r.loc["R1", "narrative_conflict"]) is True
    assert r.loc["R1", "n_rows"] == 3
    assert r.loc["R1", "what_how"] == "Closure ; Valve || "
    assert r.loc["R2", "codes"] == "515" and r.loc["R2", "n_rows"] == 1


def test_metrics():
    assert topk_any_match([["a", "b"], ["b", "a"]], [{"a"}, {"a"}], 1) == 0.5
    assert topk_any_match([["a", "b"], ["b", "a"]], [{"a"}, {"a"}], 2) == 1.0
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert abs(cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-12
    assert macro_f1(["a", "b"], ["a", "b"], ["a", "b"]) == 1.0
    lo, hi = wilson(7, 10)
    assert 0.39 < lo < 0.40 and 0.89 < hi < 0.90


def test_seeded_sample_deterministic():
    d = pd.DataFrame({"rn": [f"R{i}" for i in range(50)], "v": range(50)})
    a = seeded_sample(d.sample(frac=1, random_state=1), 10, 3)
    b = seeded_sample(d, 10, 3)
    assert a["rn"].tolist() == b["rn"].tolist()


def test_packet_is_blind():
    s = pd.DataFrame({"rn": ["R1", "R2"], "narrative": ["n1", "n2"], "classes": ["526", "515"],
                      "stratum": ["flagged", "not_flagged"], "mode": ["Air", "Rail"]})
    p, k = build_packet(s, 5, "A")
    assert list(p.columns) == ["sample_id", "narrative"]
    assert set(k["rn"]) == {"R1", "R2"} and "narrative" not in k


def test_supported():
    assert supported({"class_1": "526", "class_2": "", "cannot_tell": ""}, {"526", "OTHER"})
    assert not supported({"class_1": "515", "class_2": "", "cannot_tell": ""}, {"526"})
    assert not supported({"class_1": "526", "class_2": "", "cannot_tell": "yes"}, {"526"})
    assert supported({"class_1": "521", "class_2": "", "cannot_tell": ""}, {"517+521"}, merge=True)
    with pytest.raises(ValueError):
        supported({"class_1": "999", "class_2": "", "cannot_tell": ""}, {"526"})


def test_flag_rule():
    labels = ["a", "b", "c", "d"]
    order = labels
    p_lr = np.array([[0.7, 0.1, 0.1, 0.1], [0.7, 0.1, 0.1, 0.1], [0.5, 0.3, 0.1, 0.1], [0.7, 0.1, 0.1, 0.1]])
    p_nb = np.array([[0.8, 0.1, 0.05, 0.05], [0.1, 0.8, 0.05, 0.05], [0.6, 0.2, 0.1, 0.1], [0.8, 0.1, 0.05, 0.05]])
    cs = [{"d"}, {"d"}, {"d"}, {"b"}]
    f, pred, prob = contradicted(p_lr, p_nb, cs, labels, 0.6, order)
    # row0: both rank a, mean 0.75, d not in top3 -> flagged
    # row1: models disagree -> not flagged; row2: mean 0.55 < 0.6 -> not flagged
    # row3: C={b} is in top 3 of mean -> not flagged
    assert f.tolist() == [True, False, False, False]


def test_p8_score_and_weighted_rate():
    from p8_rq3 import score, weighted_rate
    key = pd.DataFrame({"sample_id": ["A1", "A2", "A3", "A4"], "rn": ["R1", "R2", "R3", "R4"],
                        "classes": ["526", "517", "515", "OTHER"],
                        "stratum": ["flagged", "flagged", "not_flagged", "uninformative"]})
    v = pd.DataFrame({"sample_id": ["A1", "A2", "A3", "A4"], "class_1": ["515", "521", "515", ""],
                      "class_2": ["", "", "", ""], "cannot_tell": ["", "", "", "yes"], "rater_id": ["x"] * 4})
    d = score(v, key)
    assert d["supported"].tolist() == [False, False, True, False]
    dm = score(v, key, merge=True)
    assert dm["supported"].tolist() == [False, True, True, False]
    est, lo, hi = weighted_rate(d, {"flagged": 10, "not_flagged": 80, "uninformative": 10}, 50, 1)
    assert abs(est - (10 * 1 + 80 * 0 + 10 * 1) / 100) < 1e-12
