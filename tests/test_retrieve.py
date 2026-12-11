import numpy as np
import pytest

from cir.data import Query
from cir.retrieve import fuse_scores, mask_references, retrieve_chunked, topk


def _unit(rng, n, d):
    x = rng.standard_normal((n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_fuse_scores_arithmetic():
    corpus = np.eye(3, dtype=np.float32)
    text = np.array([[1, 0, 0]], np.float32)
    ref = np.array([[0, 1, 0]], np.float32)
    instr = np.array([[0, 0, 1]], np.float32)
    s = fuse_scores(text, ref, corpus, text_weight=2.0, image_weight=0.5)
    np.testing.assert_allclose(s, [[2.0, 0.5, 0.0]])
    s = fuse_scores(text, ref, corpus, text_weight=1.0, image_weight=0.3, instr_emb=instr, instr_weight=0.7)
    np.testing.assert_allclose(s, [[1.0, 0.3, 0.7]], rtol=1e-6)
    # instr_emb ignored when its weight is 0 (the default)
    s = fuse_scores(text, ref, corpus, instr_emb=instr)
    np.testing.assert_allclose(s, [[1.0, 0.3, 0.0]], rtol=1e-6)


def test_fuse_scores_matches_formula_random():
    rng = np.random.default_rng(0)
    t, r, i, c = _unit(rng, 4, 16), _unit(rng, 4, 16), _unit(rng, 4, 16), _unit(rng, 10, 16)
    s = fuse_scores(t, r, c, text_weight=0.8, image_weight=0.2, instr_emb=i, instr_weight=0.1)
    np.testing.assert_allclose(s, 0.8 * t @ c.T + 0.2 * r @ c.T + 0.1 * i @ c.T, rtol=1e-5, atol=1e-6)
    assert s.shape == (4, 10) and s.dtype == np.float32


def test_mask_references():
    ids = ["a", "b", "c", "d"]
    queries = [Query("q0", "x", ["b"]), Query("q1", "y", ["a", "d"]), Query("q2", "z", ["not-in-corpus"])]
    s = np.zeros((3, 4), np.float32)
    out = mask_references(s, queries, ids)
    assert np.isneginf(out[0]).tolist() == [False, True, False, False]
    assert np.isneginf(out[1]).tolist() == [True, False, False, True]
    assert not np.isneginf(out[2]).any()


def test_fuse_scores_renormalises_ref():
    corpus = np.eye(3, dtype=np.float32)
    text = np.zeros((1, 3), np.float32)
    ref = np.array([[0.5, 0.5, 0.0]], np.float32)  # mean of two orthogonal unit refs, norm 0.707
    s = fuse_scores(text, ref, corpus, text_weight=1.0, image_weight=1.0)
    np.testing.assert_allclose(s, [[2 ** -0.5, 2 ** -0.5, 0.0]], rtol=1e-6)
    # zero ref row stays finite (1e-8 guard)
    s = fuse_scores(text, np.zeros((1, 3), np.float32), corpus)
    assert np.isfinite(s).all()


def test_mask_references_disabled():
    s = np.zeros((1, 2), np.float32)
    out = mask_references(s, [Query("q", "t", ["a"])], ["a", "b"], enabled=False)
    assert np.isfinite(out).all()


def test_mask_references_row_mismatch():
    with pytest.raises(ValueError):
        mask_references(np.zeros((2, 3)), [Query("q", "t", ["a"])], ["a", "b", "c"])


def test_topk_ordering():
    ids = ["a", "b", "c", "d", "e"]
    s = np.array([[0.1, 0.9, 0.5, -np.inf, 0.7],
                  [0.3, 0.3, 0.8, 0.0, 0.3]], np.float32)
    top_ids, top_s = topk(s, ids, 3)
    assert top_ids[0] == ["b", "e", "c"]
    np.testing.assert_allclose(top_s[0], [0.9, 0.7, 0.5])
    assert top_ids[1] == ["c", "a", "b"]  # ties broken by corpus order
    assert top_s.shape == (2, 3)
    # k larger than corpus returns everything, masked item last
    top_ids, top_s = topk(s, ids, 10)
    assert top_ids[0] == ["b", "e", "c", "a", "d"] and np.isneginf(top_s[0, -1])


def test_topk_matches_full_sort():
    rng = np.random.default_rng(1)
    s = rng.standard_normal((7, 200)).astype(np.float32)
    ids = [f"i{j}" for j in range(200)]
    top_ids, top_s = topk(s, ids, 20)
    ref = np.argsort(-s, axis=1)[:, :20]
    assert top_ids == [[ids[j] for j in row] for row in ref]
    np.testing.assert_allclose(top_s, np.take_along_axis(s, ref, axis=1))


@pytest.mark.parametrize("chunk", [1, 3, 7, 512])
def test_chunked_equals_unchunked(chunk):
    rng = np.random.default_rng(2)
    nq, n, d = 11, 60, 8
    corpus = _unit(rng, n, d)
    ids = [f"img{j}" for j in range(n)]
    text, ref, instr = _unit(rng, nq, d), _unit(rng, nq, d), _unit(rng, nq, d)
    queries = [Query(f"q{i}", "t", [ids[(3 * i) % n]] + ([ids[(5 * i + 1) % n]] if i % 2 else []))
               for i in range(nq)]
    w = dict(text_weight=1.0, image_weight=0.4, instr_emb=instr, instr_weight=0.2)

    full = fuse_scores(text, ref, corpus, **w)
    mask_references(full, queries, ids)
    exp_ids, exp_s = topk(full, ids, 10)

    got_ids, got_s = retrieve_chunked(text, ref, corpus, queries, ids, k=10, chunk=chunk, **w)
    assert got_ids == exp_ids
    np.testing.assert_allclose(got_s, exp_s, rtol=1e-6)
    for q, row in zip(queries, got_ids):
        assert not set(q.ref_ids) & set(row)


def test_chunked_mask_off_and_two_ref_mean():
    corpus = np.eye(20, dtype=np.float32)
    ids = [f"img{j}" for j in range(20)]
    queries = [Query("q0", "t", ["img0", "img1"])]
    ref = ((corpus[0] + corpus[1]) / 2)[None]  # unnormalised mean of 2 refs
    text = np.zeros((1, 20), np.float32)
    got_ids, _ = retrieve_chunked(text, ref, corpus, queries, ids, k=2, image_weight=1.0, mask_refs=False)
    assert set(got_ids[0]) == {"img0", "img1"}
    got_ids, _ = retrieve_chunked(text, ref, corpus, queries, ids, k=2, image_weight=1.0)
    assert not {"img0", "img1"} & set(got_ids[0])
