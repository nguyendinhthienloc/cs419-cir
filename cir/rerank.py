"""Stage-2 re-ranking: the same Qwen VLM judges each (query, candidate) pair with a Yes/No question.

score = logsumexp(logits of Yes-variants) - logsumexp(logits of No-variants) at the first
assistant position (one forward pass, no generation). This equals the log-odds of the
"yes" vs "no" answer under a softmax restricted to those variants.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from .data import ImageStore, Query
from .querygen import QwenVLM, _Timer, open_append, read_jsonl

RERANK_QUESTION = (
    "{ref_desc} Instruction: \"{instruction}\"\n"
    "Does the candidate image show {ref_obj} after applying this instruction? Answer Yes or No."
)

YES_VARIANTS = ("Yes", "yes", " Yes", " yes", "YES")
NO_VARIANTS = ("No", "no", " No", " no", "NO")


def build_rerank_messages(instruction: str, n_refs: int) -> list[dict]:
    """Messages for one pair: labelled reference image(s), the candidate image, then the question."""
    if n_refs < 1:
        raise ValueError("a query needs at least one reference image")
    if n_refs == 1:
        ref_desc, ref_obj = "Image 1 is the reference image.", "the reference image"
    else:
        nums = ", ".join(str(i + 1) for i in range(n_refs - 1)) + f" and {n_refs}"
        ref_desc, ref_obj = f"Images {nums} are the reference images.", "the reference images"
    content: list[dict] = []
    for i in range(n_refs):
        content.append({"type": "text", "text": f"Image {i + 1} (reference):"})
        content.append({"type": "image"})
    content.append({"type": "text", "text": "Candidate image:"})
    content.append({"type": "image"})
    content.append({"type": "text", "text": RERANK_QUESTION.format(
        ref_desc=ref_desc, instruction=instruction.strip(), ref_obj=ref_obj)})
    return [{"role": "user", "content": content}]


def yes_no_token_ids(tokenizer) -> tuple[list[int], list[int]]:
    """Single-token ids of the Yes and No variants ("Yes", "yes", " Yes", ...), deduplicated.

    Variants that the tokenizer splits into several tokens are skipped. The assistant turn
    starts right after '<|im_start|>assistant\\n', where "Yes"/"No" (no leading space) dominate;
    the other variants are marginalised in with logsumexp.
    """
    def ids(variants):
        out = []
        for v in variants:
            t = tokenizer.encode(v, add_special_tokens=False)
            if len(t) == 1 and t[0] not in out:
                out.append(t[0])
        return out

    y, n = ids(YES_VARIANTS), ids(NO_VARIANTS)
    if not y or not n or set(y) & set(n):
        raise ValueError(f"could not find single-token Yes/No ids in the tokenizer: {y} / {n}")
    return y, n


def _answer_logits(model, inputs, ids: list[int]):
    """float32 next-token logits for `ids` at the last position (left padding).

    Runs the backbone, then projects only the final hidden state onto the needed lm_head rows in
    float32: bf16 logits are quantised to ~0.125 at typical magnitudes, which causes ties.
    Falls back to the full model forward if the backbone / lm_head split is not available.
    """
    import torch

    backbone, head = getattr(model, "model", None), model.get_output_embeddings()
    if backbone is not None and head is not None and getattr(head, "bias", None) is None:
        h = backbone(**inputs, use_cache=False).last_hidden_state[:, -1, :].float()
        return h @ head.weight[ids].float().T
    try:
        out = model(**inputs, logits_to_keep=1, use_cache=False)
    except TypeError:  # older transformers without logits_to_keep
        out = model(**inputs, use_cache=False)
    return out.logits[:, -1, ids].float()


def _score_batch(vlm: QwenVLM, pairs: list[tuple[Query, str]], store: ImageStore,
                 max_pixels: int | None = None) -> list[float]:
    """logsumexp(Yes logits) - logsumexp(No logits) for a batch of (query, candidate id) pairs."""
    import torch

    if getattr(vlm, "_yes_no", None) is None:
        vlm._yes_no = yes_no_token_ids(vlm.processor.tokenizer)
    yes_ids, no_ids = vlm._yes_no
    msgs = [build_rerank_messages(q.text, len(q.ref_ids)) for q, _ in pairs]
    imgs = [[store.get(r) for r in q.ref_ids] + [store.get(c)] for q, c in pairs]
    inputs = vlm.encode(msgs, imgs, max_pixels=max_pixels or getattr(vlm, "rerank_max_pixels", None))
    ids = list(yes_ids) + list(no_ids)
    with torch.inference_mode():
        logits = _answer_logits(vlm.model, inputs, ids)  # [B, len(ids)] float32
    ny = len(yes_ids)
    score = torch.logsumexp(logits[:, :ny], dim=-1) - torch.logsumexp(logits[:, ny:], dim=-1)
    return score.cpu().tolist()


def rerank(vlm: QwenVLM, queries: list[Query], cand_ids: list[list[str]], store: ImageStore,
           cache_path: Path, batch_size=8, stats: dict | None = None,
           max_pixels: int | None = None,
           progress: Callable[[int, int], None] | None = None) -> dict[str, list[float]]:
    """Return {qid: [score per candidate, aligned with cand_ids[i]]}.

    Resumable JSONL cache {"qid","cands","scores","model"}: rows for the same qid are merged
    per candidate, so only (qid, candidate) pairs never scored by this model are computed.
    Pairs from several queries share a batch; a query's row is written (and flushed) as soon as
    all of its pairs are scored. `stats` receives {seconds, n, peak_mem_gb, seconds_per_query}
    for the queries that needed scoring, plus n_pairs.
    `max_pixels` caps the pixels per image for this call (default: `vlm.rerank_max_pixels`).
    The cache is not keyed on `max_pixels`: use a different cache file per image size.
    """
    if len(queries) != len(cand_ids):
        raise ValueError("queries and cand_ids must have the same length")
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    known: dict[str, dict[str, float]] = {}
    for r in read_jsonl(cache_path):
        if r.get("model", vlm.model_id) != vlm.model_id or "qid" not in r:
            continue
        known.setdefault(r["qid"], {}).update(zip(r["cands"], map(float, r["scores"])))

    # pairs still to score, grouped by qid (dedup queries / candidates)
    pending: dict[str, list[str]] = {}
    qmap: dict[str, Query] = {}
    for q, cands in zip(queries, cand_ids):
        have = known.get(q.qid, {})
        missing = [c for c in dict.fromkeys(cands) if c not in have and c not in pending.get(q.qid, [])]
        if missing:
            pending.setdefault(q.qid, []).extend(missing)
            qmap[q.qid] = q
    pairs = [(qmap[qid], c) for qid, cs in pending.items() for c in cs]
    remaining = {qid: len(cs) for qid, cs in pending.items()}
    new_scores: dict[str, dict[str, float]] = {qid: {} for qid in pending}

    with _Timer(stats) as timer, open_append(cache_path) as f:
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            scores = _score_batch(vlm, batch, store, max_pixels)
            for (q, c), s in zip(batch, scores):
                new_scores[q.qid][c] = float(s)
                remaining[q.qid] -= 1
                if remaining[q.qid] == 0:
                    got = new_scores[q.qid]
                    f.write(json.dumps({"qid": q.qid, "cands": list(got), "scores": list(got.values()),
                                        "model": vlm.model_id}, ensure_ascii=False) + "\n")
                    known.setdefault(q.qid, {}).update(got)
            f.flush()
            if progress:
                progress(min(i + batch_size, len(pairs)), len(pairs))
        timer.finish(len(pending))
        if stats is not None:
            stats["n_pairs"] = len(pairs)

    return {q.qid: [known[q.qid][c] for c in cands] for q, cands in zip(queries, cand_ids)}


def _zrow(x: np.ndarray) -> np.ndarray:
    """Row-wise z-score; rows with zero spread map to zeros (no NaN)."""
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True)
    return (x - mu) / np.where(sd > 1e-12, sd, 1.0)


def combine(stage1: np.ndarray, rerank: np.ndarray, weight: float) -> np.ndarray:
    """Row-wise z-normalise both score matrices and return z(stage1) + weight * z(rerank).

    stage1: [Q, K] stage-1 scores of each query's candidate list (as returned by `topk`).
    rerank: [Q, R] re-rank scores of the FIRST R <= K candidates of each list.
    If R == K this is plain z1 + weight * z2. If R < K (only the top-R were re-ranked), the
    first R columns get z1 + weight * z2, with z computed over those R columns only, and the
    remaining K - R columns keep their stage-1 order strictly below every re-ranked column, so
    sorting the output descending re-orders the top-R and leaves the tail as in stage 1.
    Rows with zero spread contribute zeros (no NaN).
    """
    s1 = np.asarray(stage1, dtype=np.float64)
    s2 = np.asarray(rerank, dtype=np.float64)
    if s1.ndim != 2 or s2.ndim != 2 or s1.shape[0] != s2.shape[0] or s2.shape[1] > s1.shape[1]:
        raise ValueError(f"incompatible shapes: stage1 {s1.shape} vs rerank {s2.shape}")
    r = s2.shape[1]
    head = _zrow(s1[:, :r]) + weight * _zrow(s2)
    if r == s1.shape[1]:
        return head
    tail = s1[:, r:]
    # map the tail below the head, preserving stage-1 order (and -inf for masked entries)
    sd = s1[:, :r].std(axis=-1, keepdims=True)
    sd = np.where(sd > 1e-12, sd, 1.0)
    finite_tail = np.where(np.isfinite(tail), tail, np.nan)
    tmax = np.nanmax(np.where(np.isnan(finite_tail).all(-1, keepdims=True), 0.0, finite_tail),
                     axis=-1, keepdims=True)
    hmin = head.min(axis=-1, keepdims=True) if r else np.zeros((s1.shape[0], 1))
    with np.errstate(invalid="ignore"):
        tail_out = hmin - 1.0 + (tail - tmax) / sd
    return np.concatenate([head, tail_out], axis=1)
