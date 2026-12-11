"""Score-level fusion maths of scripts/fuse_extra.py (pure numpy, no model, no cache)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import fuse_extra as fx  # noqa: E402

from cir.data import Query  # noqa: E402


def test_znorm_rows_mean0_std1_and_constant_rows():
    rng = np.random.default_rng(0)
    S = rng.standard_normal((5, 40)).astype(np.float32) * 3 + 7
    Z = fx.znorm_rows(S)
    np.testing.assert_allclose(Z.mean(1), 0, atol=1e-5)
    np.testing.assert_allclose(Z.std(1), 1, atol=1e-4)
    np.testing.assert_allclose(fx.znorm_rows(np.full((2, 4), 0.3)), 0)  # no spread -> 0, not NaN


def test_fuse_z_formula_and_affine_invariance():
    rng = np.random.default_rng(1)
    A, B = rng.random((3, 20)), rng.random((3, 20))
    want = fx.znorm_rows(A) + 0.5 * fx.znorm_rows(B)
    np.testing.assert_allclose(fx.fuse_z([A, B], [1.0, 0.5]), want, rtol=1e-5, atol=1e-6)
    # each model's score scale/offset (per query) does not matter after z-scoring
    B2 = 10 * B + rng.random((3, 1))
    np.testing.assert_allclose(fx.fuse_z([A, B2], [1.0, 0.5]), want, rtol=1e-4, atol=1e-5)
    # weight 0 drops a term
    np.testing.assert_allclose(fx.fuse_z([A, B], [1.0, 0.0]), fx.znorm_rows(A), rtol=1e-6)


def test_hand_computed_example():
    A = np.array([[1.0, 2.0, 3.0]])          # z = [-1.2247, 0, 1.2247]
    B = np.array([[30.0, 10.0, 20.0]])       # z = [1.2247, -1.2247, 0]
    np.testing.assert_allclose(fx.fuse_z([A, B], [1, 1]), [[0.0, -1.2247449, 1.2247449]], atol=1e-5)
    np.testing.assert_allclose(fx.fuse_z([A, B], [1, 2]), [[1.2247449, -2.4494897, 1.2247449]], atol=1e-5)


def test_rank_rows_masks_refs_and_appends_subset():
    ids = [f"i{j}" for j in range(6)]
    pos = {c: j for j, c in enumerate(ids)}
    q = Query("q", "t", ["i5"])
    S = np.array([[0.1, 0.9, 0.3, 0.8, 0.2, 5.0]], np.float32)
    fx.mask_refs(S, [q], pos)
    assert S[0, 5] == -np.inf
    r = fx.rank_rows(S, [q], pos, {"q": ["i0", "i4"]}, k=2)
    assert r == [[1, 3, 4, 0]]  # top-2 by score, then subset members (not in top-2) by score


class _Fake:
    def __init__(self, S):
        self.S = S

    def scores(self, qids):
        return self.S[[int(q[1:]) for q in qids]]


def test_run_grid_picks_the_helpful_model():
    rng = np.random.default_rng(2)
    n_q, n = 30, 50
    ids = [f"img{j}" for j in range(n)]
    queries = [Query(f"q{i}", "t", [ids[(i + 1) % n]]) for i in range(n_q)]
    gt = {f"q{i}": [ids[i]] for i in range(n_q)}
    noise = rng.standard_normal((n_q, n)).astype(np.float32)
    good = noise.copy() * 0.1
    good[np.arange(n_q), np.arange(n_q)] += 5.0  # model 2 ranks the target first, at a different scale
    combos = [(1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    res = fx.run_grid([_Fake(noise), _Fake(100 * good + 3)], combos, queries, ids, gt, None, chunk=7)
    assert res[2]["R@1"] == 100.0 and res[1]["R@1"] == 100.0
    assert res[0]["R@1"] < 50.0
    # chunking does not change the result
    res1 = fx.run_grid([_Fake(noise), _Fake(good)], combos, queries, ids, gt, None, chunk=1000)
    res2 = fx.run_grid([_Fake(noise), _Fake(good)], combos, queries, ids, gt, None, chunk=4)
    assert res1 == res2


def test_parse_grid():
    assert fx.parse_grid("0:1:0.25") == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert fx.parse_grid("0,0.5,2") == [0.0, 0.5, 2.0]


# ----------------------------------------------------------------------------- Combiner term in the SigLIP block

def _fake_with_extra(tmp_path, monkeypatch):
    """test_combiner's fake CIR_ROOT (tiny Combiner checkpoint included) + ref embeddings, gt and one extra model."""
    import run_pipeline as rp
    from tests.test_combiner import _fake_root, _write_csv
    cfg, ids, queries, corpus, T, I, ck = _fake_root(tmp_path, monkeypatch)
    for name in ("CODABENCH", "CACHE"):
        monkeypatch.setattr(fx, name, getattr(rp, name))
    R = rp.ref_embeddings(queries, ids, corpus)
    rp.save_emb(rp.CachePaths(cfg, "public").ref_emb, {q.qid: R[k] for k, q in enumerate(queries)}, {})
    _write_csv(rp.CODABENCH / "public-inputs" / "gt.csv", ["query_index", "retrieved_image_id"],
               [[q.qid, ids[(k + 1) % len(ids)]] for k, q in enumerate(queries)])
    rng = np.random.default_rng(3)
    d = rp.CACHE / rp.tag("fake/extra")
    d.mkdir(parents=True)
    G = rng.standard_normal((len(ids), 8)).astype(np.float32)
    with open(d / "index_public.npz", "wb") as f:
        np.savez(f, ids=np.array(ids, dtype=str), emb=G.astype(np.float16))
    rp.save_emb(d / "cq_emb_public.npy", {q.qid: rng.standard_normal(8) for q in queries},
                {q.qid: q.text for q in queries})
    return cfg, ids, queries, corpus, T, I, R, ck


def test_siglip_block_combiner_term_matches_manual(tmp_path, monkeypatch):
    from cir.combiner import Combiner
    cfg, ids, queries, corpus, T, I, R, ck = _fake_with_extra(tmp_path, monkeypatch)
    qids = [q.qid for q in queries]
    Tm, Im = np.stack([T[q] for q in qids]), np.stack([I[q] for q in qids])
    C = Combiner.load(ck).encode_queries(R, Im)
    base = fx.SigLIPBase(cfg, "public", ids, (1.0, 0.0, 3.0, 5.0))
    assert base.ckpt == ck and all(base.has(q) for q in queries)
    want = Tm @ corpus.T + 3.0 * Im @ corpus.T + 5.0 * C @ corpus.T
    np.testing.assert_allclose(base.scores(qids), want, rtol=1e-4, atol=1e-4)
    # 3 weights == combiner weight 0, and no checkpoint is loaded
    plain = fx.SigLIPBase(cfg, "public", ids, (1.0, 0.0, 3.0))
    assert plain.comb is None
    np.testing.assert_allclose(plain.scores(qids), Tm @ corpus.T + 3.0 * Im @ corpus.T, rtol=1e-4, atol=1e-4)


def test_siglip_weights_parsing():
    cfg = {"fusion": {"text_weight": 1.0, "image_weight": 0.1, "instruction_weight": 3.25},
           "combiner": {"enabled": False, "weight": 2.0}, "retriever": {"model_id": "fake/siglip"}}
    assert fx.siglip_weights(cfg, None, None) == (1.0, 0.1, 3.25, 0.0)
    assert fx.siglip_weights({**cfg, "combiner": {"enabled": True, "weight": 2.0}}, None, None)[3] == 2.0
    assert fx.siglip_weights(cfg, "1,0,3", None) == (1.0, 0.0, 3.0, 0.0)
    assert fx.siglip_weights(cfg, "1,0,3,5", None) == (1.0, 0.0, 3.0, 5.0)
    assert fx.siglip_weights(cfg, "1,0,3,5", 2.5) == (1.0, 0.0, 3.0, 2.5)


def test_main_combiner_flag_equals_fourth_weight(tmp_path, monkeypatch, capsys):
    _fake_with_extra(tmp_path, monkeypatch)
    ov = ["--override", "vlm.model_id=fake/vlm", "retriever.model_id=fake/siglip"]
    common = ["--extra", "fake/extra", "--extra-weights", "0,1", "--top", "0", *ov]
    fx.main([*common, "--siglip-weights", "1,0,3", "--combiner-weight", "5"])
    a = capsys.readouterr().out
    fx.main([*common, "--siglip-weights", "1,0,3,5"])
    b = capsys.readouterr().out
    assert "+ 5*combiner" in a and a == b
    fx.main([*common, "--siglip-weights", "1,0,3"])
    c = capsys.readouterr().out
    assert "+ 0*combiner" in c and c.split("single sources")[1] != a.split("single sources")[1]
