"""Quantitative evaluation of explicit negation subtraction on CIRR val (Option D / Bonus).

Filters CIRR val queries whose modification text contains at least one must-avoid phrase
extracted by `demo.engine.extract_negations` (e.g., "without sleeves", "no logo", "not red"),
then sweeps negation penalty weight `lambda` on top of our fused stage-1 ensemble:

    S_final(q, g) = S_base(q, g) - lambda * sum_p zscore(cos(text(p), g))

where `text(p)` and gallery vectors `g` use frozen SigLIP2-SO400M (cached `index_public.npz`).

    python scripts/eval_negation.py --siglip-weights 0,0,3,5 \
        --extra bge-vl-large-ft bge-vl-base-ft qwen3-vl-emb-2b-ft \
        --weights 1,2.5,2,2 --lambdas 0,0.1,0.2,0.3,0.5,0.75,1.0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from demo.engine import extract_negations, zscore  # noqa: E402
from cir.config import OUTPUTS  # noqa: E402
from cir.metrics import evaluate  # noqa: E402

COLS = ["R@1", "R@5", "R@10", "R@50", "mAP@10", "Rsub@1"]


def select_negation_queries(queries) -> list[tuple]:
    """Return [(query, phrases)] for every query with >= 1 extracted negation phrase."""
    out = []
    for q in queries:
        phrases = extract_negations(q.text)
        if phrases:
            out.append((q, phrases))
    return out


def apply_negation_scores(base_scores: np.ndarray, phrase_sims: list[np.ndarray], lam: float) -> np.ndarray:
    """Subtract `lam * sum_p zscore(phrase_sim_p)` from a [N] gallery score vector."""
    s = base_scores.astype(np.float64, copy=True)
    if not lam or not phrase_sims:
        return s
    for sim in phrase_sims:
        s -= lam * zscore(sim)
    return s


def sweep_lambdas(qids: list[str], base_mat: np.ndarray, neg_mats: list[list[np.ndarray]],
                  corpus_ids: list[str], gt: dict, subsets: dict | None,
                  lambdas: list[float], k: int = 50) -> list[dict]:
    """Evaluate every lambda on the negation subset -> list of metric dicts."""
    g = {q: gt[q] for q in qids if q in gt}
    sub = {q: subsets[q] for q in g if subsets and q in subsets} or None
    rows = []
    for lam in lambdas:
        ranked = {}
        for i, qid in enumerate(qids):
            if qid not in g:
                continue
            sc = apply_negation_scores(base_mat[i], neg_mats[i], lam)
            top = [j for j in np.argsort(-sc, kind="stable")[:k] if np.isfinite(sc[j])]
            ranked[qid] = [corpus_ids[j] for j in top]
        m = evaluate(ranked, g, sub)
        row = {"lambda": float(lam), "n_queries": len(g)}
        row.update({c: round(float(m.get(c, float("nan"))), 3) for c in COLS})
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--siglip-weights", default="0,0,3,5")
    ap.add_argument("--extra", nargs="+", default=["bge-vl-large-ft", "bge-vl-base-ft", "qwen3-vl-emb-2b-ft"])
    ap.add_argument("--weights", default="1,2.5,2,2")
    ap.add_argument("--lambdas", default="0,0.05,0.1,0.2,0.3,0.5,0.75,1.0")
    ap.add_argument("--split", default="public")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=str(OUTPUTS / "negation"))
    a = ap.parse_args(argv)

    import fuse_extra as fx
    from cir.index import SigLIPEncoder

    cfg = fx.apply_overrides(fx.load_config(str(fx.REPO / "configs" / "default.yaml")),
                             ["vlm.model_id=Qwen/Qwen2-VL-2B-Instruct"])
    queries = fx.load_queries(fx.CODABENCH / fx.SPLIT_DIRS[a.split] / "queries.csv")
    corpus_ids = [i for i, _ in fx.load_image_index(fx.CODABENCH / fx.SPLIT_DIRS[a.split] / "images.csv")]
    pos = {c: j for j, c in enumerate(corpus_ids)}
    gt, subsets = fx.load_ground_truth(a.split)
    neg_items = [(q, ph) for q, ph in select_negation_queries(queries) if q.qid in gt]
    print(f"Negation slice: {len(neg_items)} / {len(queries)} queries contain extracted negation phrases")
    if not neg_items:
        raise SystemExit("no negation queries found")

    neg_queries = [q for q, _ in neg_items]
    neg_qids = [q.qid for q in neg_queries]
    sw = tuple(float(x) for x in a.siglip_weights.split(","))
    w = tuple(float(x) for x in a.weights.split(","))
    siglip_src = fx.SigLIPBase(cfg, a.split, corpus_ids, sw, device="cpu")
    sources = [siglip_src] + [fx.Extra(e, a.split, corpus_ids) for e in a.extra]
    base_mat = fx.mask_refs(fx.weighted_sum([fx.znorm_rows(s.scores(neg_qids)) for s in sources], w), neg_queries, pos)

    # Encode unique negation phrases once with SigLIP2 text encoder against cached SigLIP2 gallery
    uniq_phrases = sorted({p for _, ph in neg_items for p in ph})
    print(f"Encoding {len(uniq_phrases)} unique negation phrases with {cfg['retriever']['model_id']}...")
    dev = a.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    enc = SigLIPEncoder(cfg["retriever"]["model_id"], device=dev)
    p_emb = enc.encode_texts(uniq_phrases, batch_size=64)
    p_idx = {p: i for i, p in enumerate(uniq_phrases)}
    G = siglip_src.C.astype(np.float32)  # [N, D]
    all_sims = p_emb.astype(np.float32) @ G.T  # [P, N]
    neg_mats = [[all_sims[p_idx[p]] for p in ph] for _, ph in neg_items]

    lambdas = [float(x) for x in a.lambdas.split(",")]
    rows = sweep_lambdas(neg_qids, base_mat, neg_mats, corpus_ids, gt, subsets, lambdas)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["| lambda | n | R@1 | R@5 | R@10 | R@50 | mAP@10 | Rsub@1 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['lambda']:.2f} | {r['n_queries']} | {r['R@1']:.2f} | {r['R@5']:.2f} | "
                     f"{r['R@10']:.2f} | {r['R@50']:.2f} | {r['mAP@10']:.2f} | {r['Rsub@1']:.2f} |")
    md = "\n".join(lines) + "\n"
    (out / "negation.md").write_text(md, encoding="utf-8")
    (out / "negation.json").write_text(json.dumps({"rows": rows, "n_unique_phrases": len(uniq_phrases),
                                                   "examples": [(q.qid, q.text, ph) for q, ph in neg_items[:10]]},
                                                  indent=1), encoding="utf-8")
    print(md)
    print("wrote", out)


if __name__ == "__main__":
    main()
