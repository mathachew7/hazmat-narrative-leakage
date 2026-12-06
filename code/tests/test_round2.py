import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from clean_split import clean_folds, near_dup_clusters  # noqa: E402
from common import CLASSES  # noqa: E402
from round2 import flag_precision, fold_ids, group_counts, stats_from  # noqa: E402


def test_near_dup_clusters_joins_near_copies_only():
    base = ["package found leaking at the hub during sort operation box was wet {}".format(i) for i in range(40)]
    other = ["drum tipped over on the forklift and the lid came off spilling product number {}".format(i)
             for i in range(40)]
    texts = base + other + ["completely different words about a rail tank car valve gasket failure"]
    cl = near_dup_clusters(texts, threshold=0.5, svd_components=10, top_k=5, svd_cosine_min=0.3)
    assert len(set(cl[:40])) <= 2 and len(set(cl[40:80])) <= 2
    assert not set(cl[:40]) & set(cl[40:80])
    assert cl[80] not in set(cl[:80])


def test_exact_copies_share_cluster_after_normalization():
    cl = near_dup_clusters(["Box  Wet", "box wet", "x y z"] + ["filler text {}".format(i) for i in range(5)])
    assert cl[0] == cl[1] and cl[2] != cl[0]


def test_clean_folds_keep_groups_and_clusters_together():
    rng = np.random.default_rng(0)
    groups = np.array(["g{}".format(i % 30) for i in range(300)])
    cluster = rng.integers(0, 200, 300)
    fold, purge, info = clean_folds(groups, cluster, 5, 1)
    if not info["fallback_to_group_folds_with_purge"]:
        for g in np.unique(groups):
            assert len(set(fold[groups == g])) == 1
        for c in np.unique(cluster):
            assert len(set(fold[cluster == c])) == 1
        assert not purge.any()


def test_clean_folds_fallback_purges_shared_clusters():
    groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"])
    cluster = np.zeros(10, dtype=np.int64)  # one cluster joins everything -> fallback
    fold, purge, info = clean_folds(groups, cluster, 5, 1)
    assert info["fallback_to_group_folds_with_purge"]
    assert purge.all()
    for g in "abcde":
        assert len(set(fold[groups == g])) == 1


def test_fold_ids():
    f = fold_ids([(np.array([1]), np.array([0, 2])), (np.array([0, 2]), np.array([1]))], 3)
    assert f.tolist() == [0, 1, 0]


def test_group_counts_unit_weights_match_direct():
    first = ["515", "526", "515", "OTHER"]
    top1 = ["515", "515", "526", "OTHER"]
    C = [{"515"}, {"526", "515"}, {"515"}, {"OTHER"}]
    gid = np.array([0, 0, 1, 1])
    t1, f1 = stats_from(np.ones(2), group_counts(top1, C, first, gid, 2))
    assert abs(t1 - 0.75) < 1e-12
    # per class F1: 515 tp1 fp1 fn1 -> 0.5; 526 tp0 fp1 fn1 -> 0; OTHER 1.0; others nan
    assert abs(f1 - np.mean([0.5, 0.0, 1.0])) < 1e-12
    t1b, _ = stats_from(np.array([2.0, 0.0]), group_counts(top1, C, first, gid, 2))
    assert abs(t1b - 1.0) < 1e-12


def test_flag_precision_rule():
    K = len(CLASSES)
    p = np.zeros((3, K))
    i515, i526 = CLASSES.index("515"), CLASSES.index("526")
    p[0, i526] = 0.9; p[0, i515] = 0.1          # flags (coded 515, top 526 >= 0.6, 515 in top 3? yes -> no flag)
    p[1, i526] = 0.95; p[1, :] += 0.0           # coded 515 absent from top 3 by ordering below
    p[1, CLASSES.index("OTHER")] = 0.03; p[1, CLASSES.index("517")] = 0.02
    p[2, i515] = 0.9                              # agrees -> no flag
    ref = pd.DataFrame({"rn": ["a", "b", "c"], "classes": ["515", "515", "515"],
                        "stratum": ["flagged", "flagged", "not_flagged"], "supported": [True, False, True]})
    out = flag_precision("x", p, {"a": 0, "b": 1, "c": 2}, ref, {"flagged": 10, "not_flagged": 100}, 20, 1)
    assert out["flagged"] == 1 and out["flagged_not_supported"] == 1 and out["precision"] == 1.0
