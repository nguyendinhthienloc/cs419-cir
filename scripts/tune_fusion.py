"""Grid-search the stage-1 fusion weights (and optionally rerank.weight) on CIRR val, from caches only.

Needs the caches written by run_pipeline.py (index, retrieve; rerank for --rerank):
  cache/<retriever>/index_<split>.npz, ref_emb_<split>.npy, [instr_emb_<split>.npy]
  cache/<vlm>/descriptions_<split>_<vlmkey>.jsonl
  cache/<vlm>+<retriever>/desc_emb_<split>_<vlmkey>.npy, [stage1_*.json + cache/<vlm>/rerank_<split>_<key>.jsonl]
No VLM or SigLIP model is loaded (only the small trained Combiner head, when used).

    python scripts/tune_fusion.py [--config configs/default.yaml] [--override k=v ...] [--rerank] [--limit N]
        [--combiner-weights lo:hi:step]

--combiner-weights grids combiner.weight jointly with the image/instruction weights, using the trained
Combiner checkpoint (combiner.ckpt, default cache/combiner/<retriever>/combiner.pt) on the cached reference and
instruction embeddings. Without it, the configured combiner (if combiner.enabled) is a fixed term.

Selection score = mean of R@1, R@5, R@10 and Rsub@1.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_pipeline import (CODABENCH, REPO, SPLIT_DIRS, CachePaths, apply_overrides,  # noqa: E402
                          combiner_ckpt, combiner_queries, combiner_settings, extend_for_subset,
                          final_ranking, fusion_weights, index_fingerprint, load_corpus_index,
                          load_emb, load_ground_truth, load_stage1, read_descriptions, read_rerank,
                          stage1_k, stale_stage1, subset_ranks)
from cir.config import load_config  # noqa: E402
from cir.data import load_image_index, load_queries  # noqa: E402
from cir.metrics import evaluate, recall_subset_at_k, selection_score  # noqa: E402
from cir.retrieve import retrieve_chunked  # noqa: E402  (numpy only, no model)

COLS = ["R@1", "R@5", "R@10", "R@50", "mAP@10", "Rsub@1", "score"]


def grid(lo: float, hi: float, step: float) -> list[float]:
    """lo, lo+step, ... never past hi."""
    if step <= 0 or hi < lo:
        raise SystemExit(f"bad grid {lo}:{hi}:{step} (need step > 0 and hi >= lo)")
    n = int((hi - lo) / step + 1e-9)
    return [round(lo + i * step, 4) for i in range(n + 1)]


def fused_metrics(T, R, I, corpus, corpus_ids, queries, gt, subsets, k: int, C=None, **w) -> dict:
    """Metrics of one fusion setting, via the chunked stage-1 path (no full [Q, N] matrix).
    C: Combiner query embeddings, weighted by w["comb_weight"]."""
    weights = dict(w, instr_emb=I if (I is not None and w.get("instr_weight", 0) > 0) else None,
                   comb_emb=C if (C is not None and w.get("comb_weight", 0)) else None)
    top_ids, _ = retrieve_chunked(T, R, corpus, queries, corpus_ids, k, chunk=512, **weights)
    ranked = {q.qid: ids for q, ids in zip(queries, top_ids)}
    m = evaluate(ranked, gt)
    if subsets:
        m.update(recall_subset_at_k(subset_ranks(T, R, corpus, corpus_ids, queries, subsets, **weights),
                                    gt, subsets))
    m["score"] = selection_score(m)
    return m


def _device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def print_table(rows: list[tuple[str, dict]], head: str):
    print(f"\n{head:>22} " + " ".join(f"{c:>7}" for c in COLS))
    for name, m in rows:
        print(f"{name:>22} " + " ".join(f"{m.get(c, float('nan')):7.2f}" for c in COLS))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "default.yaml"))
    ap.add_argument("--override", nargs="+", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--image-weights", default="0:1:0.05", help="lo:hi:step (default 0:1:0.05)")
    ap.add_argument("--instr-weights", default="0:0.5:0.1", help="lo:hi:step, used if instr embeddings are cached")
    ap.add_argument("--combiner-weights", default=None,
                    help="lo:hi:step; grid combiner.weight jointly (needs a trained combiner checkpoint)")
    ap.add_argument("--rerank", action="store_true", help="also grid rerank.weight on the cached stage-1 + rerank")
    ap.add_argument("--rerank-weights", default="0:3:0.25", help="lo:hi:step (default 0:3:0.25)")
    a = ap.parse_args(argv)

    cfg = apply_overrides(load_config(a.config), [x for g in a.override for x in g])
    split = cfg.get("split", "public")
    paths = CachePaths(cfg, split)
    queries = load_queries(CODABENCH / SPLIT_DIRS[split] / "queries.csv")
    gt, subsets = load_ground_truth(split)
    if not gt:
        raise SystemExit(f"no ground truth for split {split}")
    corpus_ids = [i for i, _ in load_image_index(CODABENCH / SPLIT_DIRS[split] / "images.csv")]
    corpus_ids, corpus = load_corpus_index(paths.index, corpus_ids)  # only the split's corpus
    descs = read_descriptions(paths.descriptions)
    desc, desc_txt = load_emb(paths.desc_emb)
    ref, _ = load_emb(paths.ref_emb)
    instr, instr_txt = load_emb(paths.instr_emb)
    # only embeddings of the current descriptions (a regenerated description makes its row stale)
    queries = [q for q in queries if q.qid in gt and q.qid in desc and q.qid in ref
               and q.qid in descs and desc_txt.get(q.qid) == descs[q.qid]]
    if a.limit:
        queries = queries[: a.limit]
    if not queries:
        raise SystemExit(f"no cached description embeddings with ground truth in {paths.desc_emb}")
    qids = [q.qid for q in queries]
    gt = {q: gt[q] for q in qids}
    T = np.stack([desc[q] for q in qids]).astype(np.float32)
    R = np.stack([ref[q] for q in qids]).astype(np.float32)
    has_instr = all(q.qid in instr and instr_txt.get(q.qid) == q.text for q in queries)
    I = np.stack([instr[q] for q in qids]).astype(np.float32) if has_instr else None
    tw = float(cfg["fusion"].get("text_weight", 1.0))
    k = max(50, stage1_k(cfg))  # R@50 / mAP@50 need 50 results
    print(f"tune_fusion: {len(qids)} val queries, corpus {len(corpus_ids)}, text_weight={tw}, "
          f"instr embeddings {'cached' if has_instr else 'not cached'}")

    cfg_cw, _ = combiner_settings(cfg)
    C, cws = None, [0.0]
    if a.combiner_weights or cfg_cw:
        if I is None:
            raise SystemExit("the combiner needs cached instruction embeddings (run run_pipeline --stages retrieve)")
        ck = combiner_ckpt(cfg)
        C = combiner_queries(ck, R, I, device=_device())
        cws = grid(*map(float, a.combiner_weights.split(":"))) if a.combiner_weights else [cfg_cw]
        print(f"combiner: {ck} ({'grid ' + a.combiner_weights if a.combiner_weights else f'fixed weight {cfg_cw:g}'})")

    iws = grid(*map(float, a.image_weights.split(":")))
    inws = grid(*map(float, a.instr_weights.split(":"))) if has_instr else [0.0]
    rows = []
    for cw in cws:
        for inw in inws:
            for iw in iws:
                m = fused_metrics(T, R, I, corpus, corpus_ids, queries, gt, subsets, k, C=C,
                                  text_weight=tw, image_weight=iw, instr_weight=inw, comb_weight=cw)
                name = f"iw={iw:g} inw={inw:g}" + (f" cw={cw:g}" if C is not None else "")
                rows.append((name, m, iw, inw, cw))
    print_table([(r[0], r[1]) for r in rows], "fusion")
    best = max(rows, key=lambda r: r[1]["score"])
    print(f"\nbest: fusion.image_weight={best[2]:g} fusion.instruction_weight={best[3]:g}"
          + (f" combiner.weight={best[4]:g}" if C is not None else "")
          + f" score={best[1]['score']:.2f} (R@1={best[1]['R@1']:.2f} R@5={best[1]['R@5']:.2f} "
          f"R@10={best[1]['R@10']:.2f} Rsub@1={best[1].get('Rsub@1', float('nan')):.2f})")

    if a.rerank:
        from cir.rerank import combine
        s1 = load_stage1(paths.stage1)
        stale = set(stale_stage1(s1, qids, descs, index_fingerprint(paths.index)))
        rr = read_rerank(paths.rerank, paths.vlm_id)
        top_k = int(cfg["rerank"].get("top_k", 20))
        rq = [q for q in qids if q not in stale
              and all(c in rr.get(q, {}) for c in s1["results"][q]["ids"][:top_k])]
        if not rq:
            raise SystemExit(f"no valid stage-1 + re-rank cache for the current setting: "
                             f"{paths.stage1} / {paths.rerank} (run retrieve,rerank first)")
        g = {q: gt[q] for q in rq}
        sub_rank = {}
        if subsets:  # subset order of the configured fusion, from the embeddings (never silently empty)
            ftw, fiw, finw = fusion_weights(cfg)
            sel = [i for i, q in enumerate(queries) if q.qid in set(rq)]
            if finw > 0 and I is None:
                raise SystemExit("fusion.instruction_weight > 0 but instruction embeddings are not cached")
            if cfg_cw and C is None:
                raise SystemExit("combiner.enabled but no combiner embeddings")
            sub_rank = subset_ranks(T[sel], R[sel], corpus, corpus_ids, [queries[i] for i in sel], subsets,
                                    text_weight=ftw, image_weight=fiw,
                                    instr_emb=I[sel] if finw > 0 else None, instr_weight=finw,
                                    comb_emb=C[sel] if cfg_cw else None, comb_weight=cfg_cw)
        out = []
        for w in grid(*map(float, a.rerank_weights.split(":"))):
            ranked, _ = final_ranking(s1, rr, rq, top_k, w, combine)
            m = evaluate(ranked, g)
            if subsets:
                m.update(recall_subset_at_k(extend_for_subset(ranked, sub_rank), g, subsets))
            m["score"] = selection_score(m)
            out.append((f"rerank.weight={w:g}", m, w))
        print(f"\nre-rank grid on {len(rq)} queries ({paths.rerank.name})")
        print_table([(n, m) for n, m, _ in out], "rerank")
        b = max(out, key=lambda r: r[1]["score"])
        print(f"\nbest: rerank.weight={b[2]:g} score={b[1]['score']:.2f}")


if __name__ == "__main__":
    main()
