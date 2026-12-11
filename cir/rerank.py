"""Stage-2 re-ranking: the same Qwen VLM judges each (query, candidate) pair with a Yes/No question.

score = logsumexp(logits of Yes-variants) - logsumexp(logits of No-variants) at the first
assistant position (one forward pass, no generation). This equals the log-odds of the
"yes" vs "no" answer under a softmax restricted to those variants.
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Callable

import numpy as np

from .data import ImageStore, Query
from .querygen import (LRUImages, QwenVLM, _check_version, _Timer, open_append, prefetch, read_jsonl,
                       row_matches, sanitize_instruction)

RERANK_QUESTION = (
    "{ref_desc} Instruction: \"{instruction}\"\n"
    "Does the candidate image show {ref_obj} after applying this instruction? Answer Yes or No."
)

RERANK_QUESTION_V2 = (
    "Does the candidate image show {ref_obj} with the instruction applied? Answer Yes only if both "
    "hold: (1) the change described by the instruction is clearly visible in the candidate image "
    "(objects, counts, colours, background, pose or framing as instructed), and (2) everything the "
    "instruction does not change is consistent with {ref_obj}. Otherwise answer No.\n"
    "Answer with one word: Yes or No."
)

YES_VARIANTS = ("Yes", "yes", " Yes", " yes", "YES")
NO_VARIANTS = ("No", "no", " No", " no", "NO")


def build_rerank_messages(instruction: str, n_refs: int, prompt_version: str = "v1") -> list[dict]:
    """Messages for one pair.

    v1: labelled reference image(s), the candidate image, then instruction + question.
    v2: reference image(s), then the instruction, then the candidate image LAST (so its visual
        tokens can attend to the instruction), then strict Yes/No criteria; newline-delimited.
    """
    if n_refs < 1:
        raise ValueError("a query needs at least one reference image")
    _check_version(prompt_version)
    instruction = sanitize_instruction(instruction, prompt_version)
    if prompt_version == "v2":
        return _rerank_messages_v2(instruction, n_refs)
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


def _rerank_messages_v2(instruction: str, n_refs: int) -> list[dict]:
    content: list[dict] = []
    if n_refs == 1:
        content.append({"type": "text", "text": "Reference image:\n"})
        content.append({"type": "image"})
        ref_obj = "the reference image"
    else:
        for i in range(n_refs):
            content.append({"type": "text", "text": ("\n" if i else "") + f"Image {i + 1} (reference):\n"})
            content.append({"type": "image"})
        ref_obj = "the reference images"
    content.append({"type": "text", "text": f"\nInstruction: \"{instruction.strip()}\"\n\nCandidate image:\n"})
    content.append({"type": "image"})
    content.append({"type": "text", "text": "\n" + RERANK_QUESTION_V2.format(ref_obj=ref_obj)})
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
        return h @ head.weight[ids].to(h.device, torch.float32).T
    try:
        out = model(**inputs, logits_to_keep=1, use_cache=False)
    except TypeError:  # older transformers without logits_to_keep
        out = model(**inputs, use_cache=False)
    return out.logits[:, -1, ids].float()


def _prepare_pairs(vlm: QwenVLM, pairs: list[tuple[Query, str]], images, max_pixels: int | None = None,
                   prompt_version: str = "v1"):
    """CPU side of one batch of (query, candidate id) pairs. `images` has .get(id) -> PIL image."""
    msgs = [build_rerank_messages(q.text, len(q.ref_ids), prompt_version) for q, _ in pairs]
    imgs = [[images.get(r) for r in q.ref_ids] + [images.get(c)] for q, c in pairs]
    return vlm.prepare(msgs, imgs, max_pixels=max_pixels or getattr(vlm, "rerank_max_pixels", None))


def _score_inputs(vlm: QwenVLM, inputs) -> list[float]:
    """GPU side: logsumexp(Yes logits) - logsumexp(No logits) per row of a prepared batch."""
    import torch

    if getattr(vlm, "_yes_no", None) is None:
        vlm._yes_no = yes_no_token_ids(vlm.processor.tokenizer)
    yes_ids, no_ids = vlm._yes_no
    inputs = inputs.to(vlm.model.device)
    ids = list(yes_ids) + list(no_ids)
    with torch.inference_mode():
        logits = _answer_logits(vlm.model, inputs, ids)  # [B, len(ids)] float32
    ny = len(yes_ids)
    score = torch.logsumexp(logits[:, :ny], dim=-1) - torch.logsumexp(logits[:, ny:], dim=-1)
    return score.cpu().tolist()


def _score_batch(vlm: QwenVLM, pairs: list[tuple[Query, str]], store: ImageStore,
                 max_pixels: int | None = None, prompt_version: str = "v1") -> list[float]:
    """Prepare + score one batch synchronously (no prefetch)."""
    return _score_inputs(vlm, _prepare_pairs(vlm, pairs, store, max_pixels, prompt_version))


def _valid_rerank_row(r: dict) -> bool:
    c, s = r.get("cands"), r.get("scores")
    return (isinstance(r.get("qid"), str) and isinstance(c, list) and isinstance(s, list)
            and len(c) == len(s) and all(isinstance(x, str) for x in c)
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in s))


def rerank(vlm: QwenVLM, queries: list[Query], cand_ids: list[list[str]], store: ImageStore,
           cache_path: Path, batch_size=8, stats: dict | None = None,
           max_pixels: int | None = None,
           progress: Callable[[int, int], None] | None = None,
           prompt_version: str = "v1", prefetch_batches: bool = True,
           image_cache_size: int = 256) -> dict[str, list[float]]:
    """Return {qid: [score per candidate, aligned with cand_ids[i]]}.

    Resumable JSONL cache {"qid","cands","scores","model","prompt_version"}: rows for the same
    qid are merged per candidate, so only (qid, candidate) pairs never scored by this model and
    prompt version are computed. Rows without "model", from another prompt version (missing =
    "v1"), or malformed (unequal lengths, non-finite scores) are misses.
    Pairs from several queries share a batch; a query's row is written (and flushed) as soon as
    all of its pairs are scored. `stats` receives {seconds, n, peak_mem_gb, seconds_per_query}
    for the queries that needed scoring, plus n_pairs.
    `max_pixels` caps the pixels per image for this call (default: `vlm.rerank_max_pixels`).
    The cache is not keyed on `max_pixels`: use a different cache file per image size.
    `prompt_version`: "v1" (original prompt) or "v2" (candidate last, strict criteria).
    `prefetch_batches` prepares the next batch on CPU while the GPU scores the current one, and
    decoded images are kept in an LRU of `image_cache_size` entries; neither changes the scores.
    A non-finite model score (should not happen) is stored as 0.0 with a warning.
    """
    _check_version(prompt_version)
    if len(queries) != len(cand_ids):
        raise ValueError("queries and cand_ids must have the same length")
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    known: dict[str, dict[str, float]] = {}
    n_bad = 0
    for r in read_jsonl(cache_path):
        if not row_matches(r, vlm.model_id, prompt_version):
            continue
        if not _valid_rerank_row(r):
            n_bad += 1
            continue
        known.setdefault(r["qid"], {}).update(zip(r["cands"], map(float, r["scores"])))
    if n_bad:
        warnings.warn(f"{cache_path}: ignored {n_bad} malformed re-rank row(s)")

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

    batches = [pairs[i:i + batch_size] for i in range(0, len(pairs), batch_size)]
    images = LRUImages(store, image_cache_size)  # only touched by the (single) prepare thread
    with _Timer(stats) as timer:
        if batches:
            with open_append(cache_path) as f:
                prepared = prefetch(lambda b: _prepare_pairs(vlm, b, images, max_pixels, prompt_version),
                                    batches, enabled=prefetch_batches)
                n_done = 0
                for batch, inputs in zip(batches, prepared):
                    scores = _score_inputs(vlm, inputs)
                    for (q, c), s in zip(batch, scores):
                        s = float(s)
                        if not math.isfinite(s):
                            warnings.warn(f"non-finite re-rank score for {q.qid} / {c}; stored as 0.0")
                            s = 0.0
                        new_scores[q.qid][c] = s
                        remaining[q.qid] -= 1
                        if remaining[q.qid] == 0:
                            got = new_scores[q.qid]
                            f.write(json.dumps({"qid": q.qid, "cands": list(got), "scores": list(got.values()),
                                                "model": vlm.model_id, "prompt_version": prompt_version},
                                               ensure_ascii=False, allow_nan=False) + "\n")
                            known.setdefault(q.qid, {}).update(got)
                    f.flush()
                    n_done += len(batch)
                    if progress:
                        progress(n_done, len(pairs))
        timer.finish(len(pending))
        if stats is not None:
            stats["n_pairs"] = len(pairs)

    return {q.qid: [known[q.qid][c] for c in cands] for q, cands in zip(queries, cand_ids)}


def _zrow(x: np.ndarray) -> np.ndarray:
    """Row-wise z-score; rows with zero spread map to zeros (no NaN).

    Non-finite entries are excluded from the mean/std: -inf/+inf stay -inf/+inf (e.g. masked
    references), NaN maps to 0 (neutral). All-finite input takes the original code path.
    """
    x = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(x)
    if fin.all():
        mu = x.mean(axis=-1, keepdims=True)
        sd = x.std(axis=-1, keepdims=True)
        return (x - mu) / np.where(sd > 1e-12, sd, 1.0)
    out = np.zeros_like(x)
    for i in range(x.shape[0]):
        f = fin[i]
        if f.any():
            v = x[i, f]
            sd = v.std()
            out[i, f] = (v - v.mean()) / (sd if sd > 1e-12 else 1.0)
        out[i, np.isposinf(x[i])] = np.inf
        out[i, np.isneginf(x[i])] = -np.inf
    return out


def combine(stage1: np.ndarray, rerank: np.ndarray, weight: float) -> np.ndarray:
    """Row-wise z-normalise both score matrices and return z(stage1) + weight * z(rerank).

    stage1: [Q, K] stage-1 scores of each query's candidate list (as returned by `topk`).
    rerank: [Q, R] re-rank scores of the FIRST R <= K candidates of each list.
    If R == K this is plain z1 + weight * z2. If R < K (only the top-R were re-ranked), the
    first R columns get z1 + weight * z2, with z computed over those R columns only, and the
    remaining K - R columns keep their stage-1 order strictly below every re-ranked column, so
    sorting the output descending re-orders the top-R and leaves the tail as in stage 1.
    Rows with zero spread contribute zeros (no NaN). Non-finite values are excluded from the
    statistics: a -inf stage-1 score (masked) stays -inf, a NaN re-rank score counts as neutral.
    """
    s1 = np.asarray(stage1, dtype=np.float64)
    s2 = np.asarray(rerank, dtype=np.float64)
    if s1.ndim != 2 or s2.ndim != 2 or s1.shape[0] != s2.shape[0] or s2.shape[1] > s1.shape[1]:
        raise ValueError(f"incompatible shapes: stage1 {s1.shape} vs rerank {s2.shape}")
    r = s2.shape[1]
    with np.errstate(invalid="ignore"):
        head = _zrow(s1[:, :r]) + weight * _zrow(s2)
    head = np.where(np.isnan(head), -np.inf, head)  # only from +inf + -inf; rank it last
    if r == s1.shape[1]:
        return head
    tail = s1[:, r:]
    head1 = s1[:, :r]
    # map the tail below the head, preserving stage-1 order (and -inf for masked entries)
    if np.isfinite(head1).all():
        sd = head1.std(axis=-1, keepdims=True)
    else:
        sd = np.array([[np.std(row[np.isfinite(row)]) if np.isfinite(row).any() else 0.0] for row in head1])
    sd = np.where(sd > 1e-12, sd, 1.0)
    finite_tail = np.where(np.isfinite(tail), tail, np.nan)
    tmax = np.nanmax(np.where(np.isnan(finite_tail).all(-1, keepdims=True), 0.0, finite_tail),
                     axis=-1, keepdims=True)
    if not r:
        hmin = np.zeros((s1.shape[0], 1))
    elif np.isfinite(head).all():
        hmin = head.min(axis=-1, keepdims=True)
    else:
        fh = np.where(np.isfinite(head), head, np.nan)
        allnan = np.isnan(fh).all(-1, keepdims=True)
        hmin = np.where(allnan, 0.0, np.nanmin(np.where(allnan, 0.0, fh), axis=-1, keepdims=True))
    with np.errstate(invalid="ignore"):
        tail_out = hmin - 1.0 + (tail - tmax) / sd
    return np.concatenate([head, tail_out], axis=1)
