"""Score-level fusion of the main SigLIP2 stage-1 score with extra composed-query embedding models.

Every model lives in its own embedding space, so the models are fused on SCORES, not embeddings:

    final[q] = base_w * z(S_siglip[q]) + sum_m w_m * z(S_m[q]),     z(x) = (x - mean(x)) / std(x) per query row

S_siglip = tw*cos(caption, img) + iw*cos(ref, img) + inw*cos(instruction, img) + cw*cos(Combiner(ref, instr), img)
from run_pipeline's caches, and S_m = cos(cq_m, img_m) from
scripts/eval_retriever.py's caches (cache/<model tag>/{cq_emb_<split>.npy, index_<split>.npz}). Each query's
reference images are masked after fusion. The weights w_m are grid-searched on val; the table and the best
weights are printed. No model is loaded.

    python scripts/fuse_extra.py --extra bge-vl-large gme-2b [--extra-weights 0:2:0.25] [--base-weights 1]
        [--config configs/default.yaml] [--override vlm.model_id=Qwen/Qwen2-VL-2B-Instruct ...]
        [--siglip-weights 1,0,3[,5]] [--combiner-weight 5] [--limit N] [--no-base] [--top 20]

SigLIP-block weights: --siglip-weights tw,iw,inw[,cw]; without it, the config's fusion.* weights and, if
combiner.enabled, combiner.weight. --combiner-weight W overrides cw either way (default: as above, else 0).
The combiner term needs a trained checkpoint (combiner.ckpt, default $CIR_ROOT/cache/combiner/<retriever tag>/
combiner.pt, see run_pipeline.combiner_ckpt) and the cached reference + instruction SigLIP embeddings; it is part
of the SigLIP block, i.e. added before that block's per-query z-normalisation.

--extra takes eval_retriever names (bge-vl-base, bge-vl-large, gme-2b, qwen3-vl-emb-2b, qwen3-vl-emb-2b-ft,
bge-vl-base-ft, bge-vl-large-ft) or HF ids.
--no-base fuses only the extra models (useful before the main SigLIP2 caches exist).
Selection score = mean of R@1, R@5, R@10 and Rsub@1 (cir.metrics.selection_score), as in tune_fusion.
Queries are processed in chunks (--chunk), so the full [Q, N] matrix is never held for every query at once.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_pipeline import (CACHE, CODABENCH, REPO, SPLIT_DIRS, apply_overrides, load_emb,  # noqa: E402
                          combiner_ckpt, combiner_settings, load_ground_truth, read_descriptions, tag)
from cir.config import load_config  # noqa: E402
from cir.data import Query, load_image_index, load_queries  # noqa: E402
from cir.metrics import evaluate, selection_score  # noqa: E402

COLS = ["R@1", "R@5", "R@10", "R@50", "mAP@10", "Rsub@1", "score"]
EXTRA_IDS = {"bge-vl-base": "BAAI/BGE-VL-base", "bge-vl-large": "BAAI/BGE-VL-large",
             "gme-2b": "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct", "qwen3-vl-emb-2b": "Qwen/Qwen3-VL-Embedding-2B",
             # local fine-tunes (scripts/finetune_bgevl.py): cache folder = the name (eval_retriever.cache_tag)
             "bge-vl-base-ft": "bge-vl-base-ft", "bge-vl-large-ft": "bge-vl-large-ft",
             # Qwen3-VL-Embedding-2B + query-side LoRA (scripts/finetune_qwen3emb.py); gallery = the base model's
             "qwen3-vl-emb-2b-ft": "qwen3-vl-emb-2b-ft"}


# ----------------------------------------------------------------------------- maths

def znorm_rows(S: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-row z-score: (S - row mean) / row std. Rows with zero spread become 0."""
    S = np.asarray(S, np.float32)
    mu = S.mean(axis=1, keepdims=True)
    sd = S.std(axis=1, keepdims=True)
    return (S - mu) / np.maximum(sd, eps)


def weighted_sum(Z: list[np.ndarray], weights) -> np.ndarray:
    """sum_i weights[i] * Z[i] (terms with weight 0 are skipped); a fresh array."""
    out = np.zeros_like(np.asarray(Z[0], np.float32))
    for M, w in zip(Z, weights):
        if w:
            out += w * M
    return out


def fuse_z(mats: list[np.ndarray], weights) -> np.ndarray:
    """sum_i weights[i] * znorm_rows(mats[i]): the fused score of several models' [Q, N] score matrices."""
    return weighted_sum([znorm_rows(M) for M in mats], weights)


def mask_refs(S: np.ndarray, queries: list[Query], pos: dict[str, int]) -> np.ndarray:
    for i, q in enumerate(queries):
        for r in q.ref_ids:
            j = pos.get(r)
            if j is not None:
                S[i, j] = -np.inf
    return S


def rank_rows(S: np.ndarray, queries: list[Query], pos: dict[str, int], subsets: dict | None,
              k: int) -> list[list[int]]:
    """Per row: top-k corpus indices (score desc, index asc on ties), then the query's remaining subset
    members in score order (so Recall_subset sees every member). S must already be masked."""
    n = S.shape[1]
    k = min(k, n)
    part = np.argpartition(-S, k - 1, axis=1)[:, :k] if k < n else np.tile(np.arange(n), (len(S), 1))
    ps = np.take_along_axis(S, part, axis=1)
    order = np.lexsort((part, -ps), axis=1)
    top = np.take_along_axis(part, order, axis=1)
    out = []
    for r, q in enumerate(queries):
        row = [int(j) for j in top[r] if np.isfinite(S[r, j])]
        if subsets and q.qid in subsets:
            seen = set(row)
            mem = [pos[m] for m in subsets[q.qid] if m in pos and pos[m] not in seen]
            mem.sort(key=lambda j: (-S[r, j], j))
            row += mem
        out.append(row)
    return out


# ----------------------------------------------------------------------------- loading

def parse_grid(spec: str) -> list[float]:
    """'lo:hi:step' or 'a,b,c'."""
    if ":" in spec:
        lo, hi, step = map(float, spec.split(":"))
        if step <= 0 or hi < lo:
            raise SystemExit(f"bad grid {spec} (need step > 0 and hi >= lo)")
        return [round(lo + i * step, 4) for i in range(int((hi - lo) / step + 1e-9) + 1)]
    return [float(x) for x in spec.split(",") if x.strip()]


def load_npz(path: Path, corpus_ids: list[str]) -> np.ndarray:
    """Index npz {ids, emb} -> float32 [N, D] ordered like corpus_ids. Rows were saved L2-normalised and are used
    as stored (float16 round trip, like run_pipeline.load_corpus_index)."""
    with np.load(path, allow_pickle=False) as z:
        ids, emb = [str(x) for x in z["ids"]], z["emb"].astype(np.float32)
    p = {i: n for n, i in enumerate(ids)}
    missing = [i for i in corpus_ids if i not in p]
    if missing:
        raise SystemExit(f"{path} lacks {len(missing)} corpus images (e.g. {missing[:2]})")
    return emb[[p[i] for i in corpus_ids]]


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class Extra:
    def __init__(self, name: str, split: str, corpus_ids: list[str]):
        self.name = name
        self.model_id = EXTRA_IDS.get(name, name)
        d = CACHE / tag(self.model_id)
        self.cq_path, self.index_path = d / f"cq_emb_{split}.npy", d / f"index_{split}.npz"
        if not self.cq_path.exists() or not self.index_path.exists():
            raise SystemExit(f"{name}: missing {self.cq_path} or {self.index_path} "
                             f"(run scripts/eval_retriever.py --model {name})")
        self.rows, self.texts = load_emb(self.cq_path)
        self.G = load_npz(self.index_path, corpus_ids)

    def has(self, q: Query) -> bool:
        return q.qid in self.rows and self.texts.get(q.qid, q.text) == q.text

    def scores(self, qids: list[str]) -> np.ndarray:
        return unit(np.stack([self.rows[q] for q in qids])) @ self.G.T


class SigLIPBase:
    """run_pipeline's cached SigLIP2 terms (caption, reference image, instruction, optional trained Combiner on
    reference + instruction) and its image index. weights = (tw, iw, inw) or (tw, iw, inw, cw)."""

    def __init__(self, cfg: dict, split: str, corpus_ids: list[str], weights: tuple, device: str = "cpu"):
        from run_pipeline import CachePaths
        p = CachePaths(cfg, split)
        if not p.index.exists():
            raise SystemExit(f"missing SigLIP index {p.index}: run run_pipeline --stages index,retrieve "
                             f"(or pass --no-base)")
        self.paths = p
        self.tw, self.iw, self.inw = weights[:3]
        self.cw = float(weights[3]) if len(weights) > 3 else 0.0
        self.comb, self.ckpt = None, None
        if self.cw:
            self.ckpt = combiner_ckpt(cfg)
            if not self.ckpt.exists():
                raise SystemExit(f"combiner weight {self.cw:g} but no checkpoint at {self.ckpt} "
                                 f"(run scripts/train_combiner.py or set combiner.ckpt)")
            from cir.combiner import Combiner
            self.comb = Combiner.load(self.ckpt, device)
        self.C = load_npz(p.index, corpus_ids)
        descs = read_descriptions(p.descriptions)
        self.desc, dtxt = load_emb(p.desc_emb)
        self.desc_ok = {q for q in self.desc if q in descs and dtxt.get(q) == descs[q]}  # current captions only
        self.ref, _ = load_emb(p.ref_emb)
        self.instr, self.itxt = load_emb(p.instr_emb)
        if self.tw and not self.desc_ok:
            raise SystemExit(f"no current caption embeddings in {p.desc_emb} (check --override vlm.model_id)")
        if (self.inw or self.cw) and not self.instr:
            raise SystemExit(f"instruction/combiner weight but no {p.instr_emb}")
        if self.cw and not self.ref:
            raise SystemExit(f"combiner weight but no {p.ref_emb}")

    def _instr_ok(self, q: Query) -> bool:
        return q.qid in self.instr and self.itxt.get(q.qid) == q.text

    def has(self, q: Query) -> bool:
        return ((not self.tw or q.qid in self.desc_ok) and (not self.iw or q.qid in self.ref)
                and (not self.inw or self._instr_ok(q))
                and (not self.cw or (q.qid in self.ref and self._instr_ok(q))))

    def scores(self, qids: list[str]) -> np.ndarray:
        S = np.zeros((len(qids), self.C.shape[0]), np.float32)
        for w, src in ((self.tw, self.desc), (self.iw, self.ref), (self.inw, self.instr)):
            if w:
                S += w * (unit(np.stack([src[q] for q in qids])) @ self.C.T)
        if self.cw:  # Combiner(ref, instr) query, as run_pipeline.combiner_queries
            R = np.stack([self.ref[q] for q in qids]).astype(np.float32)
            I = np.stack([self.instr[q] for q in qids]).astype(np.float32)
            S += self.cw * (unit(self.comb.encode_queries(R, I)) @ self.C.T)
        return S


# ----------------------------------------------------------------------------- grid

def run_grid(sources: list, combos: list[tuple], queries: list[Query], corpus_ids: list[str], gt: dict,
             subsets: dict | None, k: int = 50, chunk: int = 512) -> list[dict]:
    """Metrics for each weight tuple in `combos` (one weight per source). Each chunk's score matrices are
    computed and z-normalised once and shared by every combination."""
    pos = {c: j for j, c in enumerate(corpus_ids)}
    ranks: list[list[list[int]]] = [[] for _ in combos]
    for s in range(0, len(queries), chunk):
        qs = queries[s:s + chunk]
        qids = [q.qid for q in qs]
        Z = [znorm_rows(src.scores(qids)) for src in sources]
        for c, ws in enumerate(combos):
            S = weighted_sum(Z, ws)
            ranks[c].extend(rank_rows(mask_refs(S, qs, pos), qs, pos, subsets, k))
    out = []
    sub = {q: subsets[q] for q in gt if q in subsets} if subsets else None
    for ws, rk in zip(combos, ranks):
        ranked = {q.qid: [corpus_ids[j] for j in r] for q, r in zip(queries, rk)}
        m = evaluate(ranked, gt, sub)
        m["score"] = selection_score(m)
        out.append(m)
    return out


def siglip_weights(cfg: dict, spec: str | None, combiner_weight: float | None) -> tuple:
    """(tw, iw, inw, cw) from --siglip-weights tw,iw,inw[,cw], else the config; --combiner-weight overrides cw."""
    if spec:
        sw = tuple(float(x) for x in spec.split(","))
        if len(sw) not in (3, 4):
            raise SystemExit("--siglip-weights needs tw,iw,inw or tw,iw,inw,cw")
        sw = sw + (0.0,) * (4 - len(sw))
    else:
        f = cfg.get("fusion", {})
        sw = (float(f.get("text_weight", 1.0)), float(f.get("image_weight", 0.0)),
              float(f.get("instruction_weight", 0.0)), combiner_settings(cfg)[0])
    if combiner_weight is not None:
        sw = sw[:3] + (float(combiner_weight),)
    return sw


def _device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extra", nargs="+", required=True, help="eval_retriever model names or HF ids")
    ap.add_argument("--extra-weights", default="0:2:0.25", help="grid per extra model: lo:hi:step or a,b,c")
    ap.add_argument("--base-weights", default="1", help="grid for the SigLIP2 term (default 1)")
    ap.add_argument("--siglip-weights", default=None,
                    help="tw,iw,inw[,cw] inside the SigLIP2 term (default: config fusion.* + combiner.weight)")
    ap.add_argument("--combiner-weight", type=float, default=None,
                    help="fixed weight of cos(Combiner(ref, instr), img) inside the SigLIP2 term (overrides cw)")
    ap.add_argument("--no-base", action="store_true", help="fuse only the extra models")
    ap.add_argument("--config", default=str(REPO / "configs" / "default.yaml"))
    ap.add_argument("--override", nargs="+", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=512, help="queries per score chunk")
    ap.add_argument("--top", type=int, default=25, help="rows of the table to print (best first; 0 = all)")
    a = ap.parse_args(argv)

    cfg = apply_overrides(load_config(a.config), [x for g in a.override for x in g])
    split = cfg.get("split", "public")
    queries = load_queries(CODABENCH / SPLIT_DIRS[split] / "queries.csv")
    corpus_ids = [i for i, _ in load_image_index(CODABENCH / SPLIT_DIRS[split] / "images.csv")]
    gt, subsets = load_ground_truth(split)
    if not gt:
        raise SystemExit(f"no ground truth for split {split}")

    sources, names = [], []
    if not a.no_base:
        sw = siglip_weights(cfg, a.siglip_weights, a.combiner_weight)
        sources.append(SigLIPBase(cfg, split, corpus_ids, sw, device=_device()))
        names.append("siglip")
        print(f"siglip term: {sw[0]:g}*caption + {sw[1]:g}*ref + {sw[2]:g}*instruction + {sw[3]:g}*combiner "
              f"({sources[0].paths.desc_emb.parent.name}"
              + (f"; combiner {sources[0].ckpt}" if sw[3] else "") + ")")
    for e in a.extra:
        sources.append(Extra(e, split, corpus_ids))
        names.append(e)

    queries = [q for q in queries if q.qid in gt and all(s.has(q) for s in sources)]
    if a.limit:
        queries = queries[: a.limit]
    if not queries:
        raise SystemExit("no query is cached by every source (run eval_retriever / run_pipeline first)")
    gt = {q.qid: gt[q.qid] for q in queries}

    grids = ([parse_grid(a.base_weights)] if not a.no_base else []) + [parse_grid(a.extra_weights)] * len(a.extra)
    combos = [c for c in itertools.product(*grids) if any(c)]
    # single-source reference rows (each source alone, weight 1) so the gain is visible
    singles = [tuple(1.0 if i == j else 0.0 for i in range(len(sources))) for j in range(len(sources))]
    # rankings only depend on the weight ratios: keep one combination per ratio (the first seen)
    seen, uniq = set(), []
    for c in singles + combos:
        key = tuple(round(w / max(c), 6) for w in c)
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    combos = uniq
    print(f"fuse_extra: {len(queries)} queries, corpus {len(corpus_ids)}, sources {names}, "
          f"{len(combos)} weight settings")

    res = run_grid(sources, combos, queries, corpus_ids, gt, subsets, chunk=a.chunk)
    label = lambda ws: " ".join(f"{n}={w:g}" for n, w in zip(names, ws))  # noqa: E731
    width = max(22, max(len(label(c)) for c in combos))
    print("\nsingle sources (z-scored, weight 1):")
    print(f"{'':>{width}} " + " ".join(f"{c:>7}" for c in COLS))
    for c, m in zip(combos[:len(singles)], res[:len(singles)]):
        print(f"{label(c):>{width}} " + " ".join(f"{m.get(k, float('nan')):7.2f}" for k in COLS))
    order = sorted(range(len(combos)), key=lambda i: -res[i]["score"])
    shown = order if not a.top else order[:a.top]
    print(f"\nfusion grid (best {len(shown)} of {len(combos)} by score = mean(R@1, R@5, R@10, Rsub@1)):")
    print(f"{'':>{width}} " + " ".join(f"{c:>7}" for c in COLS))
    for i in shown:
        print(f"{label(combos[i]):>{width}} " + " ".join(f"{res[i].get(k, float('nan')):7.2f}" for k in COLS))
    b = order[0]
    m = res[b]
    print(f"\nbest: {label(combos[b])} score={m['score']:.2f} R@1={m['R@1']:.2f} R@5={m['R@5']:.2f} "
          f"R@10={m['R@10']:.2f} R@50={m['R@50']:.2f} mAP@10={m['mAP@10']:.2f} "
          f"Rsub@1={m.get('Rsub@1', float('nan')):.2f} (n={len(queries)})")


if __name__ == "__main__":
    main()
