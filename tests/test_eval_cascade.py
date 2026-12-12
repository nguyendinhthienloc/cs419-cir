"""scripts/eval_cascade.py on fake stage-1 lists and fake re-rank scores (no cache, no model)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_cascade as ec  # noqa: E402


def fake(n_q=40, n_c=10, seed=0):
    """Confident queries (big margin) are right at rank 1; uncertain ones (small margin) have the target at
    rank 2. The re-ranker always prefers the target."""
    rng = np.random.default_rng(seed)
    s1 = {"ranked": {}, "scores": {}}
    rr, gt = {}, {}
    for i in range(n_q):
        q = f"q{i}"
        ids = [f"{q}-c{j}" for j in range(n_c)]
        confident = i % 2 == 0
        target = ids[0] if confident else ids[1]
        top = 5.0 if confident else 3.05
        sc = [top, 3.0] + sorted(rng.uniform(0, 2.9, n_c - 2).tolist(), reverse=True)
        s1["ranked"][q], s1["scores"][q] = ids, sc
        gt[q] = [target]
        rr[q] = {c: (4.0 if c == target else float(rng.normal())) for c in ids}
    return s1, rr, gt


def test_margins():
    s1 = {"scores": {"a": [3.0, 1.0, 0.5], "b": [1.0], "c": [2.0, float("-inf")]}}
    m = ec.margins(s1)
    assert m["a"] == 2.0 and m["b"] == float("inf") and m["c"] == float("inf")


def test_rerank_head_and_missing():
    ids, sc = ["a", "b", "c"], [3.0, 2.0, 1.0]
    assert ec.rerank_head(ids, sc, {"a": 0.0, "b": 9.0}, 2, 5.0) == ["b", "a", "c"]
    assert ec.rerank_head(ids, sc, {"a": 0.0}, 2, 1.0) is None


def test_sweep_endpoints_and_gating_beats_random():
    s1, rr, gt = fake()
    taus = ec.default_taus(ec.margins(s1), [0.0, 0.5, 1.0])
    rows = ec.sweep(s1, rr, gt, None, taus, top_k=5, weight=5.0, ms_pair=100, stage1_ms=10, seeds=3)
    r0, r50, r100 = rows
    assert r0["n_reranked"] == 0 and r0["R@1"] == pytest.approx(50.0)
    assert r0["ms_per_query"] == pytest.approx(10.0)
    assert r100["frac_reranked"] == 1.0 and r100["R@1"] == pytest.approx(100.0)
    assert r100["ms_per_query"] == pytest.approx(10 + 5 * 100)
    # re-ranking only the uncertain half recovers everything; a random half does not
    assert r50["frac_reranked"] == pytest.approx(0.5) and r50["R@1"] == pytest.approx(100.0)
    assert r50["random_R@1"] < 90.0
    assert r50["ms_per_query"] == pytest.approx(10 + 0.5 * 5 * 100)


def test_missing_scores_keep_stage1():
    s1, rr, gt = fake(n_q=10)
    del rr["q1"]
    rows = ec.sweep(s1, rr, gt, None, [float("inf")], top_k=5, weight=5.0, seeds=0)
    assert rows[0]["missing"] == 1 and rows[0]["n_reranked"] == 9
    assert "random_R@1" not in rows[0]


def test_main_writes_table_and_plot(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    s1, rr, gt = fake()
    p1 = tmp_path / "stage1_fused.json"
    p1.write_text(json.dumps(s1))
    p2 = tmp_path / "rr.jsonl"
    with open(p2, "w") as f:
        for q, d in rr.items():
            f.write(json.dumps({"qid": q, "cands": list(d), "scores": list(d.values()),
                                "model": ec.VLM_ID}) + "\n")
        f.write(json.dumps({"qid": "q0", "cands": ["q0-c1"], "scores": [99.0], "model": "other"}) + "\n")
    monkeypatch.setattr(ec, "load_ground_truth", lambda split: (gt, None))
    out = tmp_path / "out"
    ec.main(["--stage1", str(p1), "--rerank", str(p2), "--out", str(out), "--top-k", "5", "--weight", "5",
             "--seeds", "2"])
    for n in ("cascade.csv", "cascade.md", "cascade.json", "cascade.png"):
        assert (out / n).exists() and (out / n).stat().st_size > 0
    rows = json.loads((out / "cascade.json").read_text())["rows"]
    assert rows[0]["R@1"] == pytest.approx(50.0) and rows[-1]["R@1"] == pytest.approx(100.0)


def test_main_missing_files(tmp_path):
    with pytest.raises(SystemExit):
        ec.main(["--stage1", str(tmp_path / "nope.json"), "--rerank", str(tmp_path / "nope.jsonl")])


def test_ensemble_agreement_and_hybrid():
    # q0: both retrievers rank candidate 0 first -> agree = 1.0
    # q1: retriever 0 ranks cand 0 first (r=0 -> 1.0), retriever 1 ranks cand 0 fourth (r=3 -> 0.25) -> agree = 0.625
    qids = ["q0", "q1"]
    top1 = {"q0": 0, "q1": 0}
    m0 = np.array([[5.0, 2.0, 1.0, 0.0], [5.0, 4.0, 3.0, 2.0]])
    m1 = np.array([[4.0, 1.0, 0.5, 0.0], [1.0, 4.0, 3.0, 2.0]])
    ag = ec.ensemble_agreement(top1, [m0, m1], qids)
    assert ag["q0"] == pytest.approx(1.0)
    assert ag["q1"] == pytest.approx(0.625)
    hy = ec.hybrid_confidence({"q0": 3.0, "q1": 1.0}, ag, alpha=0.5)
    assert hy["q0"] > hy["q1"]
