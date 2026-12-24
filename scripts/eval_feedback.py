"""Relevance feedback for Simage, measured with a simulated user on CIRR val.

A session starts from the fused stage-1 ranking of a CIRR query. Each turn shows K unseen images. If the target is
among them the session succeeds; otherwise the user marks one shown image as "more like this" (the one most similar
to the target) and/or one as "less like this" (the least similar), and the system re-scores the unseen images:

    S'(g) = S(g) + beta * mean_{p in P} F(p, g) - gamma * mean_{n in N} F(n, g)          (Rocchio in score space)
    F(x, g) = z-score over g of the mean, over retrievers, of z(cos(image x, image g))

The simulated user judges similarity with a model that is NOT part of the scorer (SigLIP-base), so the user and the
ranker do not share an embedding space. Baseline "next page": no feedback, just the next K unseen images; its success
at turn t equals Recall@(tK). Every method shows the same number of images.

beta and gamma are chosen on half of the queries (split by reference image) and reported on the other half, with a
paired bootstrap over reference images. A careless user (a share of marks placed at random) is also simulated. Runs on CPU from cached embeddings (scripts/eval_retriever.py, no --limit).

    python scripts/eval_feedback.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fuse_extra import (CACHE, CODABENCH, EXTRA_IDS, SPLIT_DIRS, load_emb, load_ground_truth,  # noqa: E402
                        load_image_index, load_queries, tag, znorm_rows)
from cir.config import OUTPUTS  # noqa: E402

METHODS = {"next page": (0, 0), "less": (0, 1), "more": (1, 0), "more + less": (1, 1)}  # which marks are given


def unit(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def load_index(folder: str, ids: list[str]) -> np.ndarray:
    with np.load(CACHE / folder / "index_public.npz", allow_pickle=False) as z:
        pos = {str(i): n for n, i in enumerate(z["ids"])}
        return unit(z["emb"][[pos[i] for i in ids]])


def feedback_matrix(Gs: list[np.ndarray]) -> np.ndarray:
    """F[x, g]: fused image-to-image affinity, z-scored per row (the self-similarity is left out of the statistics)."""
    A = np.zeros((len(Gs[0]), len(Gs[0])), np.float32)
    for G in Gs:
        S = G @ G.T
        np.fill_diagonal(S, S.mean())
        A += znorm_rows(S)
    return znorm_rows(A)


def simulate(S, F, U, targets, use, beta, gamma, k=10, turns=4, noise=0.0, seed=0):
    """First successful turn per query (1-based; turns + 1 = never). S [Q, N] has -inf on reference images.
    noise: probability that a mark lands on a random shown image instead of the intended one."""
    rng = np.random.default_rng(seed)
    first = np.full(len(S), turns + 1)
    for q in range(len(S)):
        t, seen, P, N = targets[q], np.isneginf(S[q]), [], []
        for turn in range(1, turns + 1):
            s = S[q].copy()
            if P:
                s += beta * F[P].mean(0)
            if N:
                s -= gamma * F[N].mean(0)
            s[seen] = -np.inf
            shown = np.argsort(-s, kind="stable")[:k]
            if t in shown:
                first[q] = turn
                break
            seen[shown] = True
            order = shown[np.argsort(-U[t, shown], kind="stable")]
            for on, marks, best in ((use[0], P, order[0]), (use[1], N, order[-1])):
                if on:
                    marks.append(rng.choice(shown) if noise and rng.random() < noise else best)
    return first


def success(first, turns=4):
    return [100.0 * float((first <= t).mean()) for t in range(1, turns + 1)]


def bootstrap(diff, groups, n=2000, seed=0):
    """95% CI of the mean of `diff`, resampling reference images (queries sharing one are not independent)."""
    rng = np.random.default_rng(seed)
    _, g = np.unique(groups, return_inverse=True)
    tot, cnt = np.bincount(g, diff), np.bincount(g)
    idx = rng.integers(0, len(cnt), (n, len(cnt)))
    m = tot[idx].sum(1) / cnt[idx].sum(1)
    return [100 * float(x) for x in np.percentile(m, [2.5, 97.5])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["bge-vl-large", "bge-vl-base"])
    ap.add_argument("--judge", default="google/siglip-base-patch16-224", help="the simulated user's similarity model")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--grid", default="0.25,0.5,1,1.5,2,3")
    ap.add_argument("--out", default="feedback")
    a = ap.parse_args(argv)

    queries = load_queries(CODABENCH / SPLIT_DIRS["public"] / "queries.csv")
    ids = [i for i, _ in load_image_index(CODABENCH / SPLIT_DIRS["public"] / "images.csv")]
    pos = {c: j for j, c in enumerate(ids)}
    gt, _ = load_ground_truth("public")
    Gs, S = [], 0
    for m in a.models:
        folder = tag(EXTRA_IDS[m])
        rows, _ = load_emb(CACHE / folder / "cq_emb_public.npy")
        missing = sum(q.qid not in rows for q in queries)
        if missing:
            raise SystemExit(f"{m}: {missing} queries not encoded; run scripts/eval_retriever.py --model {m}")
        G = load_index(folder, ids)
        Gs.append(G)
        S = S + znorm_rows(unit(np.stack([rows[q.qid] for q in queries])) @ G.T)
    for r, q in enumerate(queries):
        S[r, [pos[i] for i in q.ref_ids]] = -np.inf
    targets = np.array([pos[gt[q.qid][0]] for q in queries])
    refs = np.array([q.ref_ids[0] for q in queries])
    J = load_index(tag(a.judge), ids)
    U, F = J @ J.T, feedback_matrix(Gs)
    dev = np.array([int(hashlib.sha1(r.encode()).hexdigest(), 16) % 2 == 0 for r in refs])
    print(f"{len(queries)} queries: {dev.sum()} dev / {(~dev).sum()} test; scorer {a.models}; judge {a.judge}")

    grid = [float(x) for x in a.grid.split(",")]
    out = {"models": a.models, "judge": a.judge, "k": a.k, "n_dev": int(dev.sum()), "n_test": int((~dev).sum()),
           "methods": {}}
    base = None
    for name, use in METHODS.items():
        best = (-1.0, 0.0, 0.0)
        for b in (grid if use[0] else [0.0]):
            for g in (grid if use[1] else [0.0]):
                f = simulate(S[dev], F, U, targets[dev], use, b, g, a.k, a.turns)
                best = max(best, (float(np.mean(success(f, a.turns)[1:])), -b, -g))  # ties: smaller weights
        b, g = -best[1], -best[2]
        f = simulate(S[~dev], F, U, targets[~dev], use, b, g, a.k, a.turns)
        r = {"beta": b, "gamma": g, "success": [round(x, 2) for x in success(f, a.turns)]}
        if base is None:
            base = f
        else:
            r["delta_ci"] = [[round(x, 2) for x in bootstrap((f <= t).astype(float) - (base <= t), refs[~dev])]
                             for t in range(2, a.turns + 1)]
            r["noise"] = {}
            for p in (0.25, 0.5, 1.0):  # weights stay fixed; mean over 5 seeds
                rs = [success(simulate(S[~dev], F, U, targets[~dev], use, b, g, a.k, a.turns, p, sd), a.turns)
                      for sd in range(5)]
                r["noise"][str(p)] = [round(float(x), 2) for x in np.mean(rs, axis=0)]
        out["methods"][name] = r
        print(f"{name:12s} beta={b:<4g} gamma={g:<4g} success@turn " + " ".join(f"{x:6.2f}" for x in r["success"])
              + ("" if "delta_ci" not in r else f"   95% CI of gain (turns 2..): {r['delta_ci']}"), flush=True)
        for p, v in r.get("noise", {}).items():
            print(f"    {float(p):.0%} random marks:            " + " ".join(f"{x:6.2f}" for x in v))
    d = OUTPUTS / a.out
    d.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(d / "feedback.json", "w"), indent=1)
    print("wrote", d / "feedback.json")


if __name__ == "__main__":
    main()
