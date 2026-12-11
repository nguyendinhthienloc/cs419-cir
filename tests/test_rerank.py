"""Tests for cir.querygen / cir.rerank that need no model download (the VLM is mocked)."""
import json

import numpy as np
import pytest

from cir import querygen, rerank as rr
from cir.data import Query


class FakeVLM:
    def __init__(self, model_id="fake/vlm"):
        self.model_id = model_id


class FakeStore:
    def get(self, image_id):
        return image_id


Q = [Query("q1", "make it red", ["cirr:img:a"]),
     Query("q2", "two dogs instead", ["cirr:img:b", "cirr:img:c"]),
     Query("q3", "zoom out", ["cirr:img:d"])]


# ------------------------------------------------------------------ combine
def test_combine_zscores_and_weights():
    s1 = np.array([[1.0, 2.0, 3.0], [10.0, 10.0, 10.0]])
    s2 = np.array([[3.0, 2.0, 1.0], [0.0, 1.0, 2.0]])
    z = np.array([-1.0, 0.0, 1.0]) * np.sqrt(1.5)  # z-scores of [1,2,3] (population std)
    out = rr.combine(s1, s2, 0.5)
    np.testing.assert_allclose(out[0], z + 0.5 * -z)
    np.testing.assert_allclose(out[1], 0.5 * z)  # constant row -> zeros, no NaN
    assert np.isfinite(out).all()
    # weight 0 keeps the stage-1 order; z-normalisation is invariant to scale/shift
    np.testing.assert_allclose(rr.combine(s1 * 7 + 3, s2, 0.0)[0], z)


def test_combine_shape_mismatch():
    with pytest.raises(ValueError):
        rr.combine(np.zeros((2, 3)), np.zeros((2, 4)), 1.0)
    with pytest.raises(ValueError):
        rr.combine(np.zeros((2, 3)), np.zeros((3, 3)), 1.0)


def test_combine_partial_topk():
    """Only the first R of K stage-1 candidates are re-ranked: they stay on top, tail keeps order."""
    s1 = np.array([[0.9, 0.8, 0.7, 0.6, 0.5, -np.inf]])
    s2 = np.array([[-5.0, 1.0, 3.0]])  # re-ranker prefers candidate 2, then 1, then 0
    out = rr.combine(s1, s2, 10.0)
    assert out.shape == (1, 6)
    order = list(np.argsort(-out[0]))
    assert order == [2, 1, 0, 3, 4, 5]
    np.testing.assert_allclose(out[0, :3], rr.combine(s1[:, :3], s2, 10.0)[0])
    assert out[0, 5] == -np.inf and np.isfinite(out[0, :5]).all()
    # a constant stage-1 head must not produce NaN in the tail
    assert np.isfinite(rr.combine(np.array([[1.0, 1.0, 0.5]]), np.array([[0.0, 1.0]]), 1.0)).all()


# ------------------------------------------------------------------ prompts
def _images(msgs):
    return [c for c in msgs[0]["content"] if c["type"] == "image"]


def _text(msgs):
    return " ".join(c["text"] for c in msgs[0]["content"] if c["type"] == "text")


def test_querygen_prompt_one_and_two_refs():
    m1 = querygen.build_querygen_messages("make it red", 1)
    assert m1[0]["role"] == "user" and len(_images(m1)) == 1
    assert m1[0]["content"][-1]["type"] == "text"  # images first, then the text
    assert "the reference image" in _text(m1) and "make it red" in _text(m1)
    m2 = querygen.build_querygen_messages("two dogs", 2)
    assert len(_images(m2)) == 2 and "the reference images" in _text(m2)
    assert "Image 1 (reference):" in _text(m2) and "Image 2 (reference):" in _text(m2)
    kinds = [c["type"] for c in m2[0]["content"]]
    assert kinds == ["text", "image", "text", "image", "text"]  # each label precedes its image
    with pytest.raises(ValueError):
        querygen.build_querygen_messages("x", 0)


def test_rerank_prompt_one_and_two_refs():
    m1 = rr.build_rerank_messages("make it red", 1)
    assert len(_images(m1)) == 2
    t1 = _text(m1)
    assert "Image 1 (reference):" in t1 and "Candidate image:" in t1 and "Yes or No" in t1
    assert "Does the candidate image show the reference image after" in t1 and "make it red" in t1
    m2 = rr.build_rerank_messages("two dogs", 2)
    assert len(_images(m2)) == 3
    t2 = _text(m2)
    assert "Images 1 and 2 are the reference images" in t2 and "Image 2 (reference):" in t2
    c = m2[0]["content"]
    assert c[-3] == {"type": "text", "text": "Candidate image:"} and c[-2]["type"] == "image"


def test_clean_caption():
    assert querygen.clean_caption('Caption: "Three red bottles on a table."') == "Three red bottles on a table."
    assert querygen.clean_caption("**Target image:** two dogs on grass\n\nExplanation: ...") == "two dogs on grass"
    assert querygen.clean_caption("  a cat  ") == "a cat"
    long = " ".join(f"w{i}" for i in range(80))
    assert len(querygen.clean_caption(long).split()) == querygen.MAX_CAPTION_WORDS


# ------------------------------------------------------------------ querygen cache / resume
def test_generate_descriptions_resume(tmp_path, monkeypatch):
    calls = []

    def fake_batch(vlm, queries, store, max_new_tokens):
        calls.append([q.qid for q in queries])
        return [f"desc {q.qid} {len(q.ref_ids)}" for q in queries]

    monkeypatch.setattr(querygen, "_generate_batch", fake_batch)
    cache = tmp_path / "sub" / "desc.jsonl"
    vlm = FakeVLM()
    # pre-existing cache: q1 done by this model, q3 by another model, plus a truncated line
    cache.parent.mkdir()
    cache.write_text(json.dumps({"qid": "q1", "description": "old q1", "model": "fake/vlm"}) + "\n"
                     + json.dumps({"qid": "q3", "description": "other", "model": "other/vlm"}) + "\n"
                     + '{"qid": "q2", "descr', encoding="utf-8")
    stats = {}
    out = querygen.generate_descriptions(vlm, Q, FakeStore(), cache, batch_size=1, stats=stats)
    assert out == {"q1": "old q1", "q2": "desc q2 2", "q3": "desc q3 1"}
    assert calls == [["q2"], ["q3"]]
    assert stats["n"] == 2 and stats["seconds"] >= 0 and "peak_mem_gb" in stats

    # second run: nothing to do, same result read from the cache
    calls.clear()
    out2 = querygen.generate_descriptions(vlm, Q, FakeStore(), cache, batch_size=4)
    assert out2 == out and calls == []
    rows = querygen.read_jsonl(cache)
    assert {r["qid"] for r in rows if r["model"] == "fake/vlm"} == {"q1", "q2", "q3"}


def test_generate_descriptions_flushes_each_batch(tmp_path, monkeypatch):
    cache = tmp_path / "desc.jsonl"

    def failing_batch(vlm, queries, store, max_new_tokens):
        if queries[0].qid == "q3":
            raise RuntimeError("OOM")
        return ["d"] * len(queries)

    monkeypatch.setattr(querygen, "_generate_batch", failing_batch)
    with pytest.raises(RuntimeError):
        querygen.generate_descriptions(FakeVLM(), Q, FakeStore(), cache, batch_size=2)
    assert [r["qid"] for r in querygen.read_jsonl(cache)] == ["q1", "q2"]


# ------------------------------------------------------------------ rerank cache / resume
def _fake_score(calls):
    def fake(vlm, pairs, store, max_pixels=None):
        calls.append([(q.qid, c) for q, c in pairs])
        return [float(len(c) + len(q.ref_ids)) for q, c in pairs]
    return fake


def test_rerank_resume_and_alignment(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(rr, "_score_batch", _fake_score(calls))
    cache = tmp_path / "rr.jsonl"
    cache.write_text(json.dumps({"qid": "q1", "cands": ["x", "yy"], "scores": [9.0, 8.0],
                                 "model": "fake/vlm"}) + "\n", encoding="utf-8")
    cands = [["yy", "x"], ["a", "bb", "ccc"], ["dddd"]]
    stats = {}
    out = rr.rerank(FakeVLM(), Q, cands, FakeStore(), cache, batch_size=2, stats=stats)
    # q1 fully cached (order follows cand_ids, not the cache); others computed
    assert out == {"q1": [8.0, 9.0], "q2": [3.0, 4.0, 5.0], "q3": [5.0]}
    flat = [p for b in calls for p in b]
    assert flat == [("q2", "a"), ("q2", "bb"), ("q2", "ccc"), ("q3", "dddd")]
    assert all(len(b) <= 2 for b in calls)  # pairs from different queries share batches
    assert stats["n"] == 2 and stats["n_pairs"] == 4

    rows = querygen.read_jsonl(cache)
    assert [r["qid"] for r in rows] == ["q1", "q2", "q3"]
    assert rows[1]["cands"] == ["a", "bb", "ccc"] and rows[1]["scores"] == [3.0, 4.0, 5.0]

    # resume: one new candidate for q1 -> only that pair is scored
    calls.clear()
    out2 = rr.rerank(FakeVLM(), Q, [["x", "new", "yy"], ["a", "bb", "ccc"], ["dddd"]],
                     FakeStore(), cache, batch_size=8)
    assert calls == [[("q1", "new")]]
    assert out2["q1"] == [9.0, 4.0, 8.0] and out2["q2"] == out["q2"]


def test_rerank_partial_query_not_cached(tmp_path, monkeypatch):
    """A crash mid-query must not write that query's partial scores."""
    cache = tmp_path / "rr.jsonl"
    n = {"i": 0}

    def flaky(vlm, pairs, store, max_pixels=None):
        n["i"] += 1
        if n["i"] == 2:
            raise RuntimeError("boom")
        return [1.0] * len(pairs)

    monkeypatch.setattr(rr, "_score_batch", flaky)
    with pytest.raises(RuntimeError):
        rr.rerank(FakeVLM(), Q, [["x"], ["a", "b", "c"], ["d"]], FakeStore(), cache, batch_size=2)
    assert [r["qid"] for r in querygen.read_jsonl(cache)] == ["q1"]


def test_rerank_length_mismatch(tmp_path):
    with pytest.raises(ValueError):
        rr.rerank(FakeVLM(), Q, [["x"]], FakeStore(), tmp_path / "r.jsonl")


def test_yes_no_token_ids():
    class Tok:
        vocab = {"Yes": 9454, "yes": 9693, " Yes": 7414, " yes": 9834,
                 "No": 2753, "no": 2152, " No": 2308, " no": 902}

        def encode(self, s, add_special_tokens=False):
            return [self.vocab[s]] if s in self.vocab else [1, 2]  # "YES"/"NO" -> multi-token, skipped

    y, n = rr.yes_no_token_ids(Tok())
    assert y == [9454, 9693, 7414, 9834] and n == [2753, 2152, 2308, 902]


def test_rerank_passes_max_pixels(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(rr, "_score_batch", lambda vlm, pairs, store, mp=None: seen.append(mp) or [0.0] * len(pairs))
    rr.rerank(FakeVLM(), Q[:1], [["x"]], FakeStore(), tmp_path / "r.jsonl", max_pixels=200704)
    assert seen == [200704]
