"""Retrieval metrics. All values are percentages (0-100).

ranked: {qid: [image ids in rank order]}
gt:     {qid: [positive image ids]}

Averages run over the queries in `gt`; a query missing from `ranked` counts as a miss (0).
"""
from __future__ import annotations

from typing import Iterable

KS = (1, 5, 10, 25, 50)
SUBSET_KS = (1, 2, 3)


def _dedupe(ids: Iterable[str]) -> list[str]:
    seen, out = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def _mean(xs: list[float]) -> float:
    return 100.0 * sum(xs) / len(xs) if xs else 0.0


def recall_at_k(ranked: dict[str, list[str]], gt: dict[str, list[str]], ks=KS) -> dict[str, float]:
    """R@k (Hit@k, CIRR's definition): share of queries with at least one positive in the top k."""
    out = {}
    for k in ks:
        hits = []
        for qid, pos in gt.items():
            top = set(ranked.get(qid, [])[:k])
            hits.append(1.0 if top & set(pos) else 0.0)
        out[f"R@{k}"] = _mean(hits)
    return out


def recall_frac_at_k(ranked: dict[str, list[str]], gt: dict[str, list[str]], ks=KS) -> dict[str, float]:
    """Rfrac@k (standard IR recall): mean over queries of |top-k ∩ positives| / |positives|.
    Equals R@k when every query has one positive (CIRR); differs on multi-positive sets (PinPoint)."""
    out = {}
    for k in ks:
        fr = []
        for qid, pos in gt.items():
            p = set(pos)
            fr.append(len(set(ranked.get(qid, [])[:k]) & p) / len(p) if p else 0.0)
        out[f"Rfrac@{k}"] = _mean(fr)
    return out


def average_precision_at_k(ranking: list[str], positives: Iterable[str], k: int) -> float:
    """AP@k = (1 / min(k, |pos|)) * sum_{i<=k} P(i) * rel(i), over the first k positions of `ranking`
    (duplicates keep their position; a repeated positive has rel = 0)."""
    pos = set(positives)
    if not pos or k <= 0:
        return 0.0
    seen: set[str] = set()
    hits, total = 0, 0.0
    for i, img in enumerate(ranking[:k], start=1):  # slice first: ranks are positions in the submitted list
        if img in pos and img not in seen:          # a repeated positive is not relevant again
            seen.add(img)
            hits += 1
            total += hits / i
    return total / min(k, len(pos))


def map_at_k(ranked: dict[str, list[str]], gt: dict[str, list[str]], ks=KS) -> dict[str, float]:
    out = {}
    for k in ks:
        aps = [average_precision_at_k(ranked.get(qid, []), pos, k) for qid, pos in gt.items()]
        out[f"mAP@{k}"] = _mean(aps)
    return out


def recall_subset_at_k(ranked: dict[str, list[str]], gt: dict[str, list[str]],
                       subsets: dict[str, list[str]], ks=SUBSET_KS) -> dict[str, float]:
    """CIRR Recall_subset@k: the ranking is restricted to the query's subset members
    (reference already removed). Queries without a subset are skipped."""
    out = {}
    qids = [q for q in gt if q in subsets]
    for k in ks:
        hits = []
        for qid in qids:
            members = set(subsets[qid])
            sub_rank = [i for i in _dedupe(ranked.get(qid, [])) if i in members]
            hits.append(1.0 if set(sub_rank[:k]) & set(gt[qid]) else 0.0)
        out[f"Rsub@{k}"] = _mean(hits)
    return out


def evaluate(ranked: dict[str, list[str]], gt: dict[str, list[str]],
             subsets: dict[str, list[str]] | None = None) -> dict[str, float]:
    out = {}
    out.update(recall_at_k(ranked, gt))
    out.update(recall_frac_at_k(ranked, gt))
    out.update(map_at_k(ranked, gt))
    if subsets:
        out.update(recall_subset_at_k(ranked, gt, subsets))
    return out


def selection_score(m: dict[str, float]) -> float:
    """Model-selection score used by tune_fusion: mean of R@1, R@5, R@10 and Rsub@1 (if present)."""
    keys = [k for k in ("R@1", "R@5", "R@10", "Rsub@1") if k in m]
    return sum(m[k] for k in keys) / len(keys) if keys else 0.0
