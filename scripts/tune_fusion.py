"""Grid-search the stage-1 fusion weights (and optionally rerank.weight) on CIRR val, from caches only.

Needs the caches written by run_pipeline.py (index, retrieve; rerank for --rerank):
  cache/<retriever>/index_<split>.npz, ref_emb_<split>.npy, [instr_emb_<split>.npy]
  cache/<vlm>+<retriever>/desc_emb_<split>.npy, [stage1_*.json + cache/<vlm>/rerank_<split>.jsonl]
No model is loaded.

    python scripts/tune_fusion.py [--config configs/default.yaml] [--override k=v ...] [--rerank] [--limit N]

Selection score = mean of R@1, R@5, R@10 and Rsub@1.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_pipeline import (CODABENCH, REPO, SPLIT_DIRS, CachePaths, apply_overrides, extend_for_subset,  # noqa: E402
                          final_ranking, load_emb, load_ground_truth, load_stage1, read_rerank, stage1_k,
                          subset_ranks)
from cir.config import load_config  # noqa: E402
from cir.data import load_queries  # noqa: E402
from cir.metrics import evaluate, recall_subset_at_k, selection_score  # noqa: E402
from cir.retrieve import retrieve_chunked  # noqa: E402  (numpy only, no model)

COLS = ["R@1", "R@5", "R@10", "R@50", "mAP@10", "Rsub@1", "score"]


def grid(lo: float, hi: float, step: float) -> list[float]:
    n = int(round((hi - lo) / step))
    return [round(lo + i * step, 4) for i in range(n + 1)]


def fused_metrics(T, R, I, corpus, corpus_ids, queries, gt, subsets, k: int, **w) -> dict:
    """Metrics of one fusion setting, via the chunked stage-1 path (no full [Q, N] matrix)."""
    weights = dict(w, instr_emb=I if (I is not None and w.get("instr_weight", 0) > 0) else None)
    top_ids, _ = retrieve_chunked(T, R, corpus, queries, corpus_ids, k, chunk=512, **weights)
    ranked = {q.qid: ids for q, ids in zip(queries, top_ids)}
    m = evaluate(ranked, gt)
    if subsets:
        m.update(recall_subset_at_k(subset_ranks(T, R, corpus, corpus_ids, queries, subsets, **weights),
                                    gt, subsets))
    m["score"] = selection_score(m)
    return m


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
    from cir.index import load_index

    corpus_ids, corpus = load_index(paths.index)
    corpus = np.asarray(corpus, np.float32)
    desc, _ = load_emb(paths.desc_emb)
    ref, _ = load_emb(paths.ref_emb)
    instr, _ = load_emb(paths.instr_emb)
    queries = [q for q in queries if q.qid in gt and q.qid in desc and q.qid in ref]
    if a.limit:
        queries = queries[: a.limit]
    if not queries:
        raise SystemExit(f"no cached description embeddings with ground truth in {paths.desc_emb}")
    qids = [q.qid for q in queries]
    gt = {q: gt[q] for q in qids}
    T = np.stack([desc[q] for q in qids]).astype(np.float32)
    R = np.stack([ref[q] for q in qids]).astype(np.float32)
    has_instr = all(q in instr for q in qids)
    I = np.stack([instr[q] for q in qids]).astype(np.float32) if has_instr else None
    tw = float(cfg["fusion"].get("text_weight", 1.0))
    k = stage1_k(cfg)
    print(f"tune_fusion: {len(qids)} val queries, corpus {len(corpus_ids)}, text_weight={tw}, "
          f"instr embeddings {'cached' if has_instr else 'not cached'}")

    iws = grid(*map(float, a.image_weights.split(":")))
    inws = grid(*map(float, a.instr_weights.split(":"))) if has_instr else [0.0]
    rows = []
    for inw in inws:
        for iw in iws:
            m = fused_metrics(T, R, I, corpus, corpus_ids, queries, gt, subsets, k,
                              text_weight=tw, image_weight=iw, instr_weight=inw)
            rows.append((f"iw={iw:g} inw={inw:g}", m, iw, inw))
    print_table([(n, m) for n, m, _, _ in rows], "fusion")
    best = max(rows, key=lambda r: r[1]["score"])
    print(f"\nbest: fusion.image_weight={best[2]:g} fusion.instruction_weight={best[3]:g} "
          f"score={best[1]['score']:.2f} (R@1={best[1]['R@1']:.2f} R@5={best[1]['R@5']:.2f} "
          f"R@10={best[1]['R@10']:.2f} Rsub@1={best[1].get('Rsub@1', float('nan')):.2f})")

    if a.rerank:
        from cir.rerank import combine
        s1 = load_stage1(paths.stage1)
        rr = read_rerank(paths.rerank, paths.vlm_id)
        top_k = int(cfg["rerank"].get("top_k", 20))
        rq = [q for q in qids if q in s1["results"]
              and all(c in rr.get(q, {}) for c in s1["results"][q]["ids"][:top_k])]
        if not rq:
            raise SystemExit(f"no re-rank cache for the current fusion setting: {paths.stage1} / {paths.rerank}")
        g = {q: gt[q] for q in rq}
        out = []
        for w in grid(*map(float, a.rerank_weights.split(":"))):
            ranked, _ = final_ranking(s1, rr, rq, top_k, w, combine)
            m = evaluate(ranked, g)
            if subsets:
                m.update(recall_subset_at_k(extend_for_subset(ranked, s1.get("subset_rank", {})), g, subsets))
            m["score"] = selection_score(m)
            out.append((f"rerank.weight={w:g}", m, w))
        print(f"\nre-rank grid on {len(rq)} queries ({paths.rerank.name})")
        print_table([(n, m) for n, m, _ in out], "rerank")
        b = max(out, key=lambda r: r[1]["score"])
        print(f"\nbest: rerank.weight={b[2]:g} score={b[1]['score']:.2f}")


if __name__ == "__main__":
    main()
