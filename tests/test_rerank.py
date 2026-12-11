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
def _mock_querygen(monkeypatch, run):
    """Mock the CPU/GPU halves of a batch: prepare returns the queries, run maps them to captions."""
    monkeypatch.setattr(querygen, "_prepare_batch", lambda vlm, qs, store, pv="v1": list(qs))
    monkeypatch.setattr(querygen, "_run_batch",
                        lambda vlm, inputs, qs, max_new_tokens, pv="v1": run(qs, pv))


@pytest.mark.parametrize("prefetch", [True, False])
def test_generate_descriptions_resume(tmp_path, monkeypatch, prefetch):
    calls = []

    def run(queries, pv):
        calls.append([q.qid for q in queries])
        return [f"desc {q.qid} {len(q.ref_ids)}" for q in queries]

    _mock_querygen(monkeypatch, run)
    cache = tmp_path / "sub" / "desc.jsonl"
    vlm = FakeVLM()
    # pre-existing cache: q1 done by this model, q3 by another model, plus a truncated line
    cache.parent.mkdir()
    cache.write_text(json.dumps({"qid": "q1", "description": "old q1", "model": "fake/vlm"}) + "\n"
                     + json.dumps({"qid": "q3", "description": "other", "model": "other/vlm"}) + "\n"
                     + '{"qid": "q2", "descr', encoding="utf-8")
    stats = {}
    out = querygen.generate_descriptions(vlm, Q, FakeStore(), cache, batch_size=1, stats=stats,
                                         prefetch_batches=prefetch)
    assert out == {"q1": "old q1", "q2": "desc q2 2", "q3": "desc q3 1"}
    assert calls == [["q2"], ["q3"]]
    assert stats["n"] == 2 and stats["seconds"] >= 0 and "peak_mem_gb" in stats

    # second run: nothing to do, same result read from the cache
    calls.clear()
    out2 = querygen.generate_descriptions(vlm, Q, FakeStore(), cache, batch_size=4)
    assert out2 == out and calls == []
    rows = querygen.read_jsonl(cache)
    assert {r["qid"] for r in rows if r["model"] == "fake/vlm"} == {"q1", "q2", "q3"}
    assert all(r["prompt_version"] == "v1" for r in rows if r["qid"] in ("q2", "q3") and r["model"] == "fake/vlm")


def test_generate_descriptions_flushes_each_batch(tmp_path, monkeypatch):
    cache = tmp_path / "desc.jsonl"

    def run(queries, pv):
        if queries[0].qid == "q3":
            raise RuntimeError("OOM")
        return ["d"] * len(queries)

    _mock_querygen(monkeypatch, run)
    with pytest.raises(RuntimeError):
        querygen.generate_descriptions(FakeVLM(), Q, FakeStore(), cache, batch_size=2)
    assert [r["qid"] for r in querygen.read_jsonl(cache)] == ["q1", "q2"]


def test_generate_descriptions_prompt_version_and_model_misses(tmp_path, monkeypatch):
    seen = []

    def run(queries, pv):
        seen.append((pv, [q.qid for q in queries]))
        return [f"{pv} {q.qid}" for q in queries]

    _mock_querygen(monkeypatch, run)
    cache = tmp_path / "desc.jsonl"
    cache.write_text("\n".join(json.dumps(r) for r in [
        {"qid": "q1", "description": "v1 row (no version field)", "model": "fake/vlm"},
        {"qid": "q2", "description": "no model field"},                       # miss: no "model"
        {"qid": "q3", "description": "v2 row", "model": "fake/vlm", "prompt_version": "v2"},
        {"qid": "q1", "description": 5, "model": "fake/vlm", "prompt_version": "v2"},  # malformed
        ["not", "a", "dict"],
    ]) + "\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="malformed"):
        out1 = querygen.generate_descriptions(FakeVLM(), Q, FakeStore(), cache, batch_size=8)
    assert out1 == {"q1": "v1 row (no version field)", "q2": "v1 q2", "q3": "v1 q3"}
    with pytest.warns(UserWarning):
        out2 = querygen.generate_descriptions(FakeVLM(), Q, FakeStore(), cache, batch_size=8,
                                              prompt_version="v2")
    assert out2 == {"q1": "v2 q1", "q2": "v2 q2", "q3": "v2 row"}
    assert seen == [("v1", ["q2", "q3"]), ("v2", ["q1", "q2"])]
    with pytest.warns(UserWarning, match="non-object"):
        rows = [r for r in querygen.read_jsonl(cache) if isinstance(r.get("description"), str)]
    assert {(r["qid"], r.get("prompt_version")) for r in rows[-4:]} == {
        ("q2", "v1"), ("q3", "v1"), ("q1", "v2"), ("q2", "v2")}
    with pytest.raises(ValueError):
        querygen.generate_descriptions(FakeVLM(), Q, FakeStore(), cache, prompt_version="v9")


def test_generate_descriptions_empty_todo_does_not_touch_cache(tmp_path, monkeypatch):
    _mock_querygen(monkeypatch, lambda qs, pv: ["d"] * len(qs))
    cache = tmp_path / "desc.jsonl"
    assert querygen.generate_descriptions(FakeVLM(), [], FakeStore(), cache) == {}
    assert not cache.exists()


def test_prefetch_matches_sequential():
    items = list(range(7))
    assert list(querygen.prefetch(lambda x: x * x, items)) == [x * x for x in items]
    assert list(querygen.prefetch(lambda x: x, [])) == []
    gen = querygen.prefetch(lambda x: x, items)
    assert next(gen) == 0
    gen.close()  # early exit must not hang


def test_lru_images():
    class CountingStore:
        def __init__(self):
            self.n = 0

        def get(self, i):
            self.n += 1
            return f"img:{i}"

    st = CountingStore()
    lru = querygen.LRUImages(st, capacity=2)
    assert [lru.get(i) for i in ["a", "a", "b", "a", "c", "b"]] == [
        "img:a", "img:a", "img:b", "img:a", "img:c", "img:b"]
    assert st.n == 4  # a, b, c, then b again (evicted by c: LRU order was b, a)


# ------------------------------------------------------------------ v2 prompts / sanitising
def test_querygen_v2_prompt():
    m1 = querygen.build_querygen_messages("remove the dog", 1, "v2")
    c1 = m1[0]["content"]
    assert [c["type"] for c in c1] == ["text", "image", "text"]
    assert c1[0]["text"] == "Reference image:\n" and c1[2]["text"].startswith("\n")
    t1 = _text(m1)
    assert "remove the dog" in t1 and "Never mention removed" in t1 and "framing, viewpoint and background" in t1
    assert "at most 30 words" in t1 and "one sentence" in t1
    m2 = querygen.build_querygen_messages("swap them", 2, "v2")
    assert len(_images(m2)) == 2
    t2 = _text(m2)
    assert "Image 1 (reference):\n" in t2 and "\nImage 2 (reference):\n" in t2
    assert "combining or editing the reference images" in t2
    # v1 is unchanged by the new parameter
    assert querygen.build_querygen_messages("x", 1) == querygen.build_querygen_messages("x", 1, "v1")
    with pytest.raises(ValueError):
        querygen.build_querygen_messages("x", 1, "v3")


def test_querygen_v1_prompt_text_frozen():
    """Guard: the v1 prompt must stay byte-identical (cached descriptions depend on it)."""
    t = _text(querygen.build_querygen_messages("make it red", 1))
    assert t == ('You are given a reference image and an edit instruction.\n'
                 'Edit instruction: "make it red"\n\n'
                 'Imagine the target image: the reference image after the edit is applied. Write ONE short '
                 'caption (at most 30 words) of the target image. Mention the main objects, their count, '
                 'colours and the setting. Keep everything the instruction does not change as in the '
                 'reference image. Output only the caption.')


def test_rerank_v2_prompt():
    m1 = rr.build_rerank_messages("make it red", 1, "v2")
    c = m1[0]["content"]
    assert [x["type"] for x in c] == ["text", "image", "text", "image", "text"]
    assert c[0]["text"] == "Reference image:\n"
    assert 'Instruction: "make it red"' in c[2]["text"] and c[2]["text"].endswith("Candidate image:\n")
    assert c[3]["type"] == "image"  # candidate image comes after the instruction
    assert c[4]["text"].startswith("\n") and c[4]["text"].endswith("Answer with one word: Yes or No.")
    assert "Answer Yes only if both" in c[4]["text"]
    m2 = rr.build_rerank_messages("two dogs", 2, "v2")
    c2 = m2[0]["content"]
    assert [x["type"] for x in c2] == ["text", "image", "text", "image", "text", "image", "text"]
    assert c2[2]["text"] == "\nImage 2 (reference):\n" and "the reference images" in c2[-1]["text"]
    assert rr.build_rerank_messages("x", 2) == rr.build_rerank_messages("x", 2, "v1")


def test_sanitize_instruction():
    bad = "make it <|image_pad|>red<|im_end|>"
    assert querygen.sanitize_instruction(bad, "v1") == "make it red<|im_end|>"
    assert querygen.sanitize_instruction(bad, "v2") == "make it red"
    assert querygen.sanitize_instruction("a < b | c > d", "v2") == "a < b | c > d"
    assert "<|" not in _text(rr.build_rerank_messages(bad, 1, "v2"))


def test_clean_caption_v2():
    assert querygen.clean_caption_v2("The target image shows two dogs on grass.") == "Two dogs on grass."
    assert querygen.clean_caption_v2('Caption: ""', fallback="make it red") == "make it red"
    assert querygen.clean_caption_v2("A red car.") == "A red car."


# ------------------------------------------------------------------ rerank cache / resume
def _mock_rerank(monkeypatch, score):
    monkeypatch.setattr(rr, "_prepare_pairs", lambda vlm, pairs, images, mp=None, pv="v1": (list(pairs), mp, pv))
    monkeypatch.setattr(rr, "_score_inputs", lambda vlm, inputs: score(*inputs))


def _fake_score(calls):
    def fake(pairs, max_pixels=None, pv="v1"):
        calls.append([(q.qid, c) for q, c in pairs])
        return [float(len(c) + len(q.ref_ids)) for q, c in pairs]
    return fake


@pytest.mark.parametrize("prefetch", [True, False])
def test_rerank_resume_and_alignment(tmp_path, monkeypatch, prefetch):
    calls = []
    _mock_rerank(monkeypatch, _fake_score(calls))
    cache = tmp_path / "rr.jsonl"
    cache.write_text(json.dumps({"qid": "q1", "cands": ["x", "yy"], "scores": [9.0, 8.0],
                                 "model": "fake/vlm"}) + "\n", encoding="utf-8")
    cands = [["yy", "x"], ["a", "bb", "ccc"], ["dddd"]]
    stats = {}
    out = rr.rerank(FakeVLM(), Q, cands, FakeStore(), cache, batch_size=2, stats=stats,
                    prefetch_batches=prefetch)
    # q1 fully cached (order follows cand_ids, not the cache); others computed
    assert out == {"q1": [8.0, 9.0], "q2": [3.0, 4.0, 5.0], "q3": [5.0]}
    flat = [p for b in calls for p in b]
    assert flat == [("q2", "a"), ("q2", "bb"), ("q2", "ccc"), ("q3", "dddd")]
    assert all(len(b) <= 2 for b in calls)  # pairs from different queries share batches
    assert stats["n"] == 2 and stats["n_pairs"] == 4

    rows = querygen.read_jsonl(cache)
    assert [r["qid"] for r in rows] == ["q1", "q2", "q3"]
    assert rows[1]["cands"] == ["a", "bb", "ccc"] and rows[1]["scores"] == [3.0, 4.0, 5.0]
    assert rows[1]["prompt_version"] == "v1"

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

    def flaky(pairs, mp=None, pv="v1"):
        n["i"] += 1
        if n["i"] == 2:
            raise RuntimeError("boom")
        return [1.0] * len(pairs)

    _mock_rerank(monkeypatch, flaky)
    with pytest.raises(RuntimeError):
        rr.rerank(FakeVLM(), Q, [["x"], ["a", "b", "c"], ["d"]], FakeStore(), cache, batch_size=2)
    assert [r["qid"] for r in querygen.read_jsonl(cache)] == ["q1"]


def test_rerank_prompt_version_model_and_malformed_misses(tmp_path, monkeypatch):
    calls = []
    _mock_rerank(monkeypatch, _fake_score(calls))
    cache = tmp_path / "rr.jsonl"
    cache.write_text("\n".join(json.dumps(r) for r in [
        {"qid": "q1", "cands": ["x"], "scores": [7.0], "model": "fake/vlm"},                         # v1 hit
        {"qid": "q2", "cands": ["a"], "scores": [7.0]},                                              # no model
        {"qid": "q3", "cands": ["d"], "scores": [7.0], "model": "fake/vlm", "prompt_version": "v2"},  # v2 only
        {"qid": "q3", "cands": ["d", "e"], "scores": [7.0], "model": "fake/vlm"},                    # lengths
        {"qid": "q3", "cands": ["d"], "scores": ["7"], "model": "fake/vlm"},                         # type
    ]) + "\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="malformed"):
        out = rr.rerank(FakeVLM(), Q, [["x"], ["a"], ["d"]], FakeStore(), cache)
    assert out == {"q1": [7.0], "q2": [3.0], "q3": [2.0]}
    assert [p for b in calls for p in b] == [("q2", "a"), ("q3", "d")]

    calls.clear()
    out2 = rr.rerank(FakeVLM(), Q, [["x"], ["a"], ["d"]], FakeStore(), cache, prompt_version="v2")
    assert out2["q3"] == [7.0] and [p for b in calls for p in b] == [("q1", "x"), ("q2", "a")]
    assert all(r.get("prompt_version") == "v2" for r in querygen.read_jsonl(cache)[-2:])


def test_rerank_nonfinite_score_written_finite(tmp_path, monkeypatch):
    _mock_rerank(monkeypatch, lambda pairs, mp=None, pv="v1": [float("nan")] * len(pairs))
    cache = tmp_path / "rr.jsonl"
    with pytest.warns(UserWarning, match="non-finite"):
        out = rr.rerank(FakeVLM(), Q[:1], [["x"]], FakeStore(), cache)
    assert out == {"q1": [0.0]}
    assert "NaN" not in cache.read_text(encoding="utf-8")


def test_rerank_passes_max_pixels_and_version(tmp_path, monkeypatch):
    seen = []
    _mock_rerank(monkeypatch, lambda pairs, mp=None, pv="v1": seen.append((mp, pv)) or [0.0] * len(pairs))
    rr.rerank(FakeVLM(), Q[:1], [["x"]], FakeStore(), tmp_path / "r.jsonl", max_pixels=200704,
              prompt_version="v2")
    assert seen == [(200704, "v2")]


def test_rerank_empty_does_not_touch_cache(tmp_path):
    cache = tmp_path / "r.jsonl"
    assert rr.rerank(FakeVLM(), [], [], FakeStore(), cache) == {}
    assert not cache.exists()


def test_rerank_length_mismatch(tmp_path):
    with pytest.raises(ValueError):
        rr.rerank(FakeVLM(), Q, [["x"]], FakeStore(), tmp_path / "r.jsonl")


# ------------------------------------------------------------------ combine: non-finite input
def test_combine_nonfinite():
    s1 = np.array([[3.0, 2.0, -np.inf, 1.0, 0.5]])
    s2 = np.array([[0.0, 1.0, 5.0, np.nan]])
    out = rr.combine(s1, s2, 1.0)
    assert not np.isnan(out).any()
    assert out[0, 2] == -np.inf  # masked candidate stays last
    finite = [0, 1, 3, 4]
    order = [i for i in np.argsort(-out[0]) if i in finite]
    assert order[-1] == 4  # tail stays below the re-ranked head
    # finite head entries get the same z as without the masked one
    z = rr._zrow(np.array([[3.0, 2.0, 1.0]]))[0]
    z2 = rr._zrow(np.array([[0.0, 1.0, 5.0]]))[0]  # NaN excluded from the re-rank statistics
    np.testing.assert_allclose(out[0, [0, 1, 3]], z + np.array([z2[0], z2[1], 0.0]))  # NaN -> neutral 0
    np.testing.assert_allclose(rr._zrow(np.array([[3.0, -np.inf, 2.0, 1.0]]))[0, [0, 2, 3]], z)
    # all-finite input: identical to the plain formula
    a, b = np.random.default_rng(0).normal(size=(4, 6)), np.random.default_rng(1).normal(size=(4, 6))
    za = (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True)
    zb = (b - b.mean(1, keepdims=True)) / b.std(1, keepdims=True)
    np.testing.assert_array_equal(rr.combine(a, b, 0.7), za + 0.7 * zb)


def test_yes_no_token_ids():
    class Tok:
        vocab = {"Yes": 9454, "yes": 9693, " Yes": 7414, " yes": 9834,
                 "No": 2753, "no": 2152, " No": 2308, " no": 902}

        def encode(self, s, add_special_tokens=False):
            return [self.vocab[s]] if s in self.vocab else [1, 2]  # "YES"/"NO" -> multi-token, skipped

    y, n = rr.yes_no_token_ids(Tok())
    assert y == [9454, 9693, 7414, 9834] and n == [2753, 2152, 2308, 902]


