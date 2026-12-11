import pytest

from cir.metrics import (average_precision_at_k, evaluate, map_at_k, recall_at_k, recall_frac_at_k,
                         recall_subset_at_k, selection_score)

GT = {"q1": ["a"], "q2": ["b", "c"], "q3": ["d"]}
RANKED = {"q1": ["x", "a", "y"], "q2": ["b", "x", "c"]}  # q3 missing -> miss


def test_recall_with_missing_query():
    r = recall_at_k(RANKED, GT, ks=(1, 2, 5))
    assert r["R@1"] == pytest.approx(100 / 3)   # only q2
    assert r["R@2"] == pytest.approx(200 / 3)   # q1, q2
    assert r["R@5"] == pytest.approx(200 / 3)   # q3 missing counts as a miss


def test_recall_frac_multiple_positives():
    r = recall_frac_at_k(RANKED, GT, ks=(1, 2, 3))
    # q1: 0, 1, 1 ; q2 (2 positives): 1/2, 1/2, 2/2 ; q3 missing: 0
    assert r["Rfrac@1"] == pytest.approx(100 * (0 + 0.5 + 0) / 3)
    assert r["Rfrac@2"] == pytest.approx(100 * (1 + 0.5 + 0) / 3)
    assert r["Rfrac@3"] == pytest.approx(100 * (1 + 1 + 0) / 3)
    # Hit@1 already counts q2 as a full hit
    assert recall_at_k(RANKED, GT, ks=(1,))["R@1"] == pytest.approx(100 / 3)


def test_ap_multiple_positives():
    # q2: hits at 1 and 3 -> (1/1 + 2/3) / min(5, 2)
    assert average_precision_at_k(["b", "x", "c"], ["b", "c"], 5) == pytest.approx((1 + 2 / 3) / 2)
    # k=2: hit at 1 only, normalised by min(2, 2) = 2
    assert average_precision_at_k(["b", "x", "c"], ["b", "c"], 2) == pytest.approx(0.5)
    # k=1: normalised by min(1, 2) = 1
    assert average_precision_at_k(["b", "x", "c"], ["b", "c"], 1) == pytest.approx(1.0)
    # single positive at rank 2
    assert average_precision_at_k(["x", "a"], ["a"], 5) == pytest.approx(0.5)
    assert average_precision_at_k([], ["a"], 5) == 0.0


def test_map_at_k():
    m = map_at_k(RANKED, GT, ks=(1, 5))
    assert m["mAP@1"] == pytest.approx(100 / 3)                      # q1 0, q2 1, q3 0
    assert m["mAP@5"] == pytest.approx(100 * (0.5 + (1 + 2 / 3) / 2 + 0) / 3)


def test_duplicates_do_not_inflate_ap():
    # the duplicate occupies rank 2, so "b" is at rank 3: (1/1 + 2/3) / 2
    assert average_precision_at_k(["a", "a", "b"], ["a", "b"], 3) == pytest.approx((1 + 2 / 3) / 2)
    # a duplicate cannot push a positive into the top k
    assert average_precision_at_k(["x", "x", "a"], ["a"], 2) == 0.0
    assert average_precision_at_k(["a"], ["a"], 0) == 0.0


def test_recall_subset():
    subsets = {"q1": ["a", "y"], "q2": ["x", "c"]}  # q3 has no subset -> skipped
    r = recall_subset_at_k(RANKED, GT, subsets, ks=(1, 2))
    # q1 restricted ranking [a, y] -> hit@1; q2 restricted [x, c] -> miss@1, hit@2
    assert r["Rsub@1"] == pytest.approx(50.0)
    assert r["Rsub@2"] == pytest.approx(100.0)


def test_recall_subset_missing_query_is_miss():
    gt = {"q1": ["a"], "q4": ["e"]}
    subsets = {"q1": ["a"], "q4": ["e", "f"]}
    r = recall_subset_at_k({"q1": ["a"]}, gt, subsets, ks=(1,))
    assert r["Rsub@1"] == pytest.approx(50.0)


def test_evaluate_keys_and_percent_scale():
    ranked = {"q1": ["a"], "q2": ["c"]}
    gt = {"q1": ["a"], "q2": ["c"]}
    m = evaluate(ranked, gt, subsets={"q1": ["a"], "q2": ["c"]})
    for k in (1, 5, 10, 25, 50):
        assert m[f"R@{k}"] == m[f"Rfrac@{k}"] == m[f"mAP@{k}"] == 100.0
    assert m["Rsub@1"] == m["Rsub@2"] == m["Rsub@3"] == 100.0
    assert "Rsub@1" not in evaluate(ranked, gt)
    assert selection_score(m) == 100.0
