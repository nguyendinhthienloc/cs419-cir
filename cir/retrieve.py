"""Stage-1 retrieval: fused cosine scores, reference masking, top-k. Pure numpy.

All embeddings are assumed L2-normalised, so a dot product is a cosine similarity.
"""
from __future__ import annotations

import numpy as np

from cir.data import Query


def _f32(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def _unit(x: np.ndarray) -> np.ndarray:
    x = _f32(x)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def fuse_scores(text_emb: np.ndarray, ref_emb: np.ndarray, corpus_emb: np.ndarray,
                text_weight=1.0, image_weight=0.3,
                instr_emb: np.ndarray | None = None, instr_weight=0.0,
                comb_emb: np.ndarray | None = None, comb_weight=0.0) -> np.ndarray:
    """[Q, N] = text_weight*cos(text, corpus) + image_weight*cos(ref, corpus) + instr_weight*cos(instr, corpus)
               + comb_weight*cos(comb, corpus).

    comb_emb is the trained Combiner's query embedding (cir.combiner); ignored when None or comb_weight == 0.
    text/ref/instr/comb rows are re-normalised (the mean of two reference embeddings has norm < 1).
    For a large corpus use retrieve_chunked, which never builds the full [Q, N] matrix.
    """
    corpus_t = _f32(corpus_emb).T
    scores = text_weight * (_unit(text_emb) @ corpus_t)  # text may be a mean of several captions
    if image_weight:
        scores += image_weight * (_unit(ref_emb) @ corpus_t)
    if instr_emb is not None and instr_weight:
        scores += instr_weight * (_unit(instr_emb) @ corpus_t)
    if comb_emb is not None and comb_weight:
        scores += comb_weight * (_unit(comb_emb) @ corpus_t)
    return scores


def mask_references(scores: np.ndarray, queries: list[Query], corpus_ids: list[str],
                    enabled: bool = True) -> np.ndarray:
    """Set each query's own reference image(s) to -inf (CIRR never counts the reference as a target).

    Modifies `scores` in place and returns it. Row i belongs to queries[i]. enabled=False is a no-op.
    """
    if not enabled:
        return scores
    if len(queries) != scores.shape[0]:
        raise ValueError(f"{len(queries)} queries for {scores.shape[0]} score rows")
    pos = {cid: j for j, cid in enumerate(corpus_ids)}
    rows, cols = [], []
    for i, q in enumerate(queries):
        for r in q.ref_ids:
            j = pos.get(r)
            if j is not None:
                rows.append(i)
                cols.append(j)
    if rows:
        scores[rows, cols] = -np.inf
    return scores


def topk(scores: np.ndarray, corpus_ids: list[str], k: int) -> tuple[list[list[str]], np.ndarray]:
    """Top-k per row by descending score (ties broken by lower corpus index). Returns (ids, scores [Q, k])."""
    q, n = scores.shape
    k = min(k, n)
    if k <= 0:
        return [[] for _ in range(q)], np.zeros((q, 0), dtype=scores.dtype)
    if k < n:
        part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    else:
        part = np.broadcast_to(np.arange(n), (q, n)).copy()
    part_scores = np.take_along_axis(scores, part, axis=1)
    # sort by score desc, then index asc, for deterministic output
    order = np.lexsort((part, -part_scores), axis=1)
    idx = np.take_along_axis(part, order, axis=1)
    top_scores = np.take_along_axis(part_scores, order, axis=1)
    ids = [[corpus_ids[j] for j in row] for row in idx]
    return ids, top_scores


def retrieve_chunked(text_emb: np.ndarray, ref_emb: np.ndarray, corpus_emb: np.ndarray,
                     queries: list[Query], corpus_ids: list[str], k: int, chunk: int = 512,
                     mask_refs: bool = True, **weights) -> tuple[list[list[str]], np.ndarray]:
    """fuse_scores + mask_references + topk over chunks of queries, so the full [Q, N] matrix is never built.

    This is the main stage-1 path. `weights` are passed to fuse_scores (text_weight, image_weight,
    instr_emb, instr_weight, comb_emb, comb_weight); instr_emb and comb_emb, if given, are sliced per chunk
    like text_emb.
    mask_refs=False keeps reference images rankable (disables the CIRR self-mask).
    """
    weights = dict(weights)
    instr_emb = weights.pop("instr_emb", None)
    comb_emb = weights.pop("comb_emb", None)
    corpus = _f32(corpus_emb)
    all_ids: list[list[str]] = []
    all_scores = []
    for s in range(0, len(queries), chunk):
        e = s + chunk
        sc = fuse_scores(text_emb[s:e], ref_emb[s:e], corpus,
                         instr_emb=None if instr_emb is None else instr_emb[s:e],
                         comb_emb=None if comb_emb is None else comb_emb[s:e], **weights)
        mask_references(sc, queries[s:e], corpus_ids, enabled=mask_refs)
        ids, top = topk(sc, corpus_ids, k)
        all_ids.extend(ids)
        all_scores.append(top)
    kk = min(k, len(corpus_ids))
    scores = np.concatenate(all_scores) if all_scores else np.zeros((0, kk), np.float32)
    return all_ids, scores
