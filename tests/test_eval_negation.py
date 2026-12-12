"""Unit tests for scripts/eval_negation.py (no model download)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_negation as en  # noqa: E402
from cir.data import Query  # noqa: E402


def test_select_negation_queries():
    qs = [
        Query("q0", "same dog but without grass", ["i0"]),
        Query("q1", "make it red", ["i1"]),
        Query("q2", "no logo and not blue", ["i2"]),
    ]
    sel = en.select_negation_queries(qs)
    assert [q.qid for q, _ in sel] == ["q0", "q2"]
    assert sel[0][1] == ["grass"]
    assert sel[1][1] == ["logo", "blue"]


def test_negation_subtraction_flips_false_positive():
    # Candidate 0 is a false positive containing the forbidden concept (high phrase_sim),
    # Candidate 1 is the true target (low phrase_sim).
    base = np.array([[2.1, 2.0, 0.5]])
    phrase_sims = [[np.array([0.9, 0.1, 0.2])]]
    corpus = ["fp", "target", "other"]
    gt = {"q0": ["target"]}
    rows = en.sweep_lambdas(["q0"], base, phrase_sims, corpus, gt, None, [0.0, 0.5])
    assert rows[0]["R@1"] == pytest.approx(0.0)
    assert rows[1]["R@1"] == pytest.approx(100.0)
