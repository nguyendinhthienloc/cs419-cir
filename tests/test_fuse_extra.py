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
