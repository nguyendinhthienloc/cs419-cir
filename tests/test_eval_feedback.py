"""scripts/eval_feedback.py: the simulated session on a tiny hand-made gallery."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_feedback as ef  # noqa: E402


def world(n=30):
    x = np.linspace(0, 1, n)                      # images on a line; the target is the last one
    sim = 1 - np.abs(x[:, None] - x[None])
    S = -x[None].copy()                           # stage 1 ranks the target last
    S[0, 0] = -np.inf                             # the reference image
    return S.astype(np.float32), ef.znorm_rows(sim), sim, np.array([n - 1])


def test_next_page_equals_recall():
    S, F, U, t = world()
    assert ef.simulate(S, F, U, t, (0, 0), 0, 0, k=10, turns=4)[0] == 3      # rank 29 of 29 -> third page
    assert ef.simulate(S, F, U, t, (0, 0), 0, 0, k=5, turns=4)[0] == 5       # never within 4 pages


def test_feedback_reaches_the_target_sooner():
    # two looks, A (0-19) and B (20-29). Stage 1 shows four A images and one B image first, then A before B.
    look = np.array([0] * 20 + [1] * 10)
    sim = np.where(look[:, None] == look[None], 0.9, 0.1) + np.eye(30) * 0.1
    S = -np.arange(30, dtype=np.float32)[None]
    S[0, 20] = 1.0
    F, t = ef.znorm_rows(sim), np.array([25])
    assert ef.simulate(S, F, sim, t, (0, 0), 0, 0, k=5, turns=4)[0] == 5
    for use in ((1, 0), (0, 1), (1, 1)):
        assert ef.simulate(S, F, sim, t, use, 20, 20, k=5, turns=4)[0] <= 3


def test_success_is_cumulative():
    np.testing.assert_allclose(ef.success(np.array([1, 2, 5]), 4), [100 / 3, 200 / 3, 200 / 3, 200 / 3])


def test_bootstrap_is_paired_by_group():
    lo, hi = ef.bootstrap(np.ones(6), np.array(list("aabbcc")))
    assert lo == hi == 100.0
