"""Uncertainty-gated re-rank cascade on CIRR val, from EXISTING caches (no model is loaded).

Stage 1 is the fused list (SigLIP block + BGE-VL terms, scripts/write_fused.py). The VLM yes/no re-ranker is
applied only to queries whose stage-1 top-1/top-2 margin is below tau:

    margin(q) = s1[q][0] - s1[q][1]        (fused z-score units, comparable across queries)
    re-rank q  iff  margin(q) < tau        -> final head = combine(stage1 top-k, rerank top-k, weight)

For each tau the script reports R@1, R@5, R@10, mAP@10 and Rsub@1 against the fraction re-ranked and the estimated
cost per query:  ms/query = stage1_ms + fraction * top_k * ms_per_pair. A random gate re-ranking the same fraction
(mean over --seeds seeds) is the baseline that shows whether the margin is a useful uncertainty signal.

    python scripts/eval_cascade.py [--stage1 outputs/public-fused-ft/stage1_fused.json]
        [--rerank cache/Qwen__Qwen2-VL-2B-Instruct/rerank_public_px200704_bfloat16.jsonl]
        [--top-k 20] [--weight 0.5] [--ms-pair 178] [--stage1-ms 336] [--out outputs/cascade]

Defaults are under $CIR_ROOT. Writes <out>/cascade.csv, cascade.md, cascade.json and cascade.png.
Costs: 178 ms per (query, candidate) pair on the L4 (EXPERIMENTS section 9); stage 1 = 293 ms caption +
3.4 ms SigLIP2 text + 23.8 ms BGE-VL-large + 15.5 ms BGE-VL-base + search, about 336 ms/query.
Queries whose top-k is not fully scored in the cache keep their stage-1 order (counted in "missing").
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_pipeline import load_ground_truth, read_rerank  # noqa: E402
from cir.config import CACHE, OUTPUTS  # noqa: E402
from cir.metrics import evaluate  # noqa: E402
from cir.rerank import combine  # noqa: E402

COLS = ["R@1", "R@5", "R@10", "mAP@10", "Rsub@1"]
VLM_ID = "Qwen/Qwen2-VL-2B-Instruct"


def margins(s1: dict) -> dict[str, float]:
    """Top-1 minus top-2 stage-1 score per query (+inf when a list has fewer than 2 finite scores)."""
    out = {}
    for qid, sc in s1["scores"].items():
        f = [x for x in sc[:2] if x is not None and np.isfinite(x)]
        out[qid] = float(f[0] - f[1]) if len(f) == 2 else float("inf")
    return out


def ensemble_agreement(top1_idx: dict[str, int], source_score_matrices: list[np.ndarray],
                       qids: list[str]) -> dict[str, float]:
    """Mean reciprocal rank agreement of the fused top-1 candidate across M individual retrievers.
    For each query q and retriever m, r_m = number of gallery items scoring strictly higher than top1(q).
    agree(q) = mean_m(1 / (1 + r_m)) in (0, 1]. Higher = retrievers agree (confident); lower = disagree."""
    m_cnt = len(source_score_matrices)
    if m_cnt == 0:
        return {q: float("inf") for q in qids}
    out = {}
    for i, q in enumerate(qids):
        j = top1_idx.get(q)
        if j is None:
            out[q] = float("inf")
            continue
        acc = 0.0
        for mat in source_score_matrices:
            row = mat[i]
            s_top = row[j]
            if not np.isfinite(s_top):
                continue
            rank0 = int(np.sum(row > s_top))
            acc += 1.0 / (1.0 + rank0)
        out[q] = acc / m_cnt
    return out


def hybrid_confidence(margin_map: dict[str, float], agree_map: dict[str, float],
                      alpha: float = 0.5) -> dict[str, float]:
    """Z-scored combination of margin and ensemble agreement: (1 - alpha)*z(margin) + alpha*z(agree)."""
    qids = [q for q in margin_map if q in agree_map]
    mv = np.asarray([margin_map[q] for q in qids], dtype=np.float64)
    av = np.asarray([agree_map[q] for q in qids], dtype=np.float64)
    def _zn(v):
        fin = np.isfinite(v)
        if not fin.any():
            return np.zeros_like(v)
        mu, sd = float(v[fin].mean()), float(v[fin].std())
        out = np.where(fin, (v - mu) / (sd if sd > 1e-12 else 1.0), float("inf"))
        return out
    zm, za = _zn(mv), _zn(av)
    return {q: float((1.0 - alpha) * zm[i] + alpha * za[i]) for i, q in enumerate(qids)}


def rerank_head(ids: list[str], sc: list[float], rr: dict[str, float], top_k: int, weight: float) -> list[str] | None:
    """Re-ordered list (top_k head re-scored, tail unchanged), or None if a head candidate lacks a score."""
    head = ids[:top_k]
    if not head or any(c not in rr for c in head):
        return None
    comb = combine(np.asarray([sc[:len(head)]], np.float64), np.asarray([[rr[c] for c in head]]), weight)[0]
    order = np.argsort(-comb, kind="stable")
    return [head[i] for i in order] + list(ids[len(head):])


def cascade(s1: dict, rr: dict[str, dict[str, float]], gate: set[str], top_k: int, weight: float
            ) -> tuple[dict[str, list[str]], int, int]:
    """Rankings when only queries in `gate` are re-ranked -> (ranked, n re-ranked, n gated but unscored)."""
    ranked, n, miss = {}, 0, 0
    for qid, ids in s1["ranked"].items():
        out = None
        if qid in gate:
            out = rerank_head(ids, s1["scores"][qid], rr.get(qid, {}), top_k, weight)
            if out is None:
                miss += 1
            else:
                n += 1
        ranked[qid] = out if out is not None else list(ids)
    return ranked, n, miss


def default_taus(m: dict[str, float], fractions=None) -> list[float]:
    """Thresholds that re-rank 0%, 5%, ..., 100% of the queries (quantiles of the margin)."""
    fr = fractions if fractions is not None else [i / 20 for i in range(21)]
    v = np.sort(np.asarray([x for x in m.values() if np.isfinite(x)]))
    taus = []
    for f in fr:
        if f <= 0:
            t = float(v[0]) if len(v) else 0.0          # nothing strictly below the minimum
        elif f >= 1:
            t = float("inf")
        else:
            t = float(v[min(int(np.ceil(f * len(v))), len(v) - 1)])
        if t not in taus:
            taus.append(t)
    return taus


def sweep(s1: dict, rr: dict, gt: dict, subsets: dict | None, taus: list[float], top_k: int = 20,
          weight: float = 0.5, ms_pair: float = 178.0, stage1_ms: float = 336.0, seeds: int = 5,
          conf: dict[str, float] | None = None) -> list[dict]:
    qids = [q for q in s1["ranked"] if q in gt]
    s1 = {"ranked": {q: s1["ranked"][q] for q in qids}, "scores": {q: s1["scores"][q] for q in qids}}
    g = {q: gt[q] for q in qids}
    sub = {q: subsets[q] for q in qids if q in subsets} if subsets else None
    m = conf if conf is not None else margins(s1)
    rows = []
    for tau in taus:
        gate = {q for q in qids if m[q] < tau}
        ranked, n, miss = cascade(s1, rr, gate, top_k, weight)
        met = evaluate(ranked, g, sub)
        frac = n / max(len(qids), 1)
        row = {"tau": tau, "n_queries": len(qids), "n_reranked": n, "missing": miss, "frac_reranked": frac,
               "ms_per_query": stage1_ms + frac * top_k * ms_pair}
        row.update({c: met.get(c, float("nan")) for c in COLS})
        if seeds:  # random gate with the same number of queries
            rnd = []
            for s in range(seeds):
                rs = np.random.default_rng(s)
                pick = set(rs.choice(qids, size=len(gate), replace=False).tolist()) if gate else set()
                rk, _, _ = cascade(s1, rr, pick, top_k, weight)
                rnd.append(evaluate(rk, g, sub))
            for c in ("R@1", "mAP@10"):
                row[f"random_{c}"] = float(np.mean([r.get(c, float("nan")) for r in rnd]))
        rows.append(row)
    return rows


def write_outputs(rows: list[dict], out: Path, meta: dict,
                  extra_curves: dict[str, list[dict]] | None = None) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with open(out / "cascade.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    lines = ["| tau | re-ranked | ms/query | R@1 | R@5 | R@10 | mAP@10 | Rsub@1 | random-gate R@1 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['tau']:.3f} | {100 * r['frac_reranked']:.0f}% | {r['ms_per_query']:,.0f} | "
                     f"{r['R@1']:.2f} | {r['R@5']:.2f} | {r['R@10']:.2f} | {r['mAP@10']:.2f} | {r['Rsub@1']:.2f} | "
                     f"{r.get('random_R@1', float('nan')):.2f} |")
    if extra_curves:
        for name, erows in extra_curves.items():
            lines.append(f"\n### Signal: {name}\n")
            lines.append("| tau | re-ranked | ms/query | R@1 | R@5 | R@10 | mAP@10 | Rsub@1 |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in erows:
                lines.append(f"| {r['tau']:.3f} | {100 * r['frac_reranked']:.0f}% | {r['ms_per_query']:,.0f} | "
                             f"{r['R@1']:.2f} | {r['R@5']:.2f} | {r['R@10']:.2f} | {r['mAP@10']:.2f} | {r['Rsub@1']:.2f} |")
    (out / "cascade.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    def _clean(rs):
        return [{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()} for r in rs]
    payload = {"meta": meta, "rows": _clean(rows)}
    if extra_curves:
        payload["extra_curves"] = {k: _clean(v) for k, v in extra_curves.items()}
    with open(out / "cascade.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    paths = [out / "cascade.csv", out / "cascade.md", out / "cascade.json"]
    try:
        paths.append(plot(rows, out / "cascade.png", meta, extra_curves=extra_curves))
    except ImportError:
        print("matplotlib missing: no plot (pip install matplotlib)")
    return paths


def plot(rows: list[dict], path: Path, meta: dict,
         extra_curves: dict[str, list[dict]] | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, green, purple, ink, ink2 = "#257de0", "#f47230", "#1e9e5a", "#7b43c4", "#191919", "#666666"
    palette = [green, purple, "#c4436b"]
    x = [r["ms_per_query"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    ax.plot(x, [r["R@1"] for r in rows], color=blue, lw=2, marker="o", ms=4, label="margin gate (top1 - top2)")
    if extra_curves:
        for idx, (name, erows) in enumerate(extra_curves.items()):
            ax.plot([r["ms_per_query"] for r in erows], [r["R@1"] for r in erows],
                    color=palette[idx % len(palette)], lw=2, marker="^", ms=4, label=name)
    if "random_R@1" in rows[0]:
        ax.plot(x, [r["random_R@1"] for r in rows], color=orange, lw=2, marker="s", ms=4, ls="--",
                label=f"random gate (mean of {meta.get('seeds')} seeds)")
    for r in rows:  # label a few operating points with the fraction re-ranked
        f = r["frac_reranked"]
        if any(abs(f - t) < 0.026 for t in (0.0, 0.25, 0.5, 1.0)):
            ax.annotate(f"{100 * f:.0f}%", (r["ms_per_query"], r["R@1"]), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=8, color=ink2)
    ax.set_xlabel("estimated ms / query (stage 1 + re-ranked fraction x top-k x ms/pair)", color=ink)
    ax.set_ylabel("R@1 (%)", color=ink)
    ax.set_title(f"CIRR val: R@1 vs cost of re-ranking the top {meta['top_k']} (w {meta['weight']:g})",
                 fontsize=10, color=ink)
    ax.grid(True, color="#e6e6e6", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, 0.01, f"costs are estimates: {meta['ms_pair']:g} ms/pair, stage 1 {meta['stage1_ms']:g} ms (L4); "
                         f"n = {rows[0]['n_queries']} queries", fontsize=7, color=ink2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage1", default=str(OUTPUTS / "public-fused-ft" / "stage1_fused.json"))
    ap.add_argument("--rerank", default=str(CACHE / "Qwen__Qwen2-VL-2B-Instruct" /
                                            "rerank_public_px200704_bfloat16.jsonl"))
    ap.add_argument("--model-id", default=VLM_ID, help="only re-rank rows written by this model")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--weight", type=float, default=0.5)
    ap.add_argument("--ms-pair", type=float, default=178.0)
    ap.add_argument("--stage1-ms", type=float, default=336.0)
    ap.add_argument("--taus", default=None, help="comma-separated thresholds (default: 0,5,...,100%% quantiles)")
    ap.add_argument("--seeds", type=int, default=5, help="random-gate seeds (0 = no baseline)")
    ap.add_argument("--extra", nargs="+", default=None,
                    help="extra retriever names for ensemble-disagreement + hybrid gating (uses fuse_extra caches)")
    ap.add_argument("--siglip-weights", default="1,0,3,5", help="tw,iw,inw,cw for SigLIP source when --extra is set")
    ap.add_argument("--no-siglip", action="store_true", help="exclude SigLIP source from ensemble disagreement")
    ap.add_argument("--hybrid-alpha", type=float, default=0.5, help="weight on ensemble agreement in hybrid gate")
    ap.add_argument("--split", default="public")
    ap.add_argument("--out", default=str(OUTPUTS / "cascade"))
    a = ap.parse_args(argv)

    for p in (a.stage1, a.rerank):
        if not Path(p).exists():
            raise SystemExit(f"missing {p} (set CIR_ROOT to the Drive folder that holds outputs/ and cache/)")
    s1 = json.load(open(a.stage1, encoding="utf-8"))
    rr = read_rerank(Path(a.rerank), a.model_id)
    gt, subsets = load_ground_truth(a.split)
    if not gt:
        raise SystemExit(f"no ground truth for split {a.split}")
    qids = [q for q in s1["ranked"] if q in gt]
    m_map = margins({"scores": {q: s1["scores"][q] for q in qids}})
    taus = [float(x) for x in a.taus.split(",")] if a.taus else default_taus(m_map)
    rows = sweep(s1, rr, gt, subsets, taus, a.top_k, a.weight, a.ms_pair, a.stage1_ms, a.seeds, conf=m_map)

    extra_curves = {}
    if a.extra:
        import fuse_extra as fx
        cfg = fx.apply_overrides(fx.load_config(str(fx.REPO / "configs" / "default.yaml")),
                                 ["vlm.model_id=Qwen/Qwen2-VL-2B-Instruct"])
        corpus_ids = [i for i, _ in fx.load_image_index(fx.CODABENCH / fx.SPLIT_DIRS[a.split] / "images.csv")]
        pos = {c: j for j, c in enumerate(corpus_ids)}
        sw = tuple(float(x) for x in a.siglip_weights.split(","))
        sources = [] if a.no_siglip else [fx.SigLIPBase(cfg, a.split, corpus_ids, sw, device="cpu")]
        sources += [fx.Extra(e, a.split, corpus_ids) for e in a.extra]
        mats = [src.scores(qids) for src in sources]
        top1_idx = {q: pos[s1["ranked"][q][0]] for q in qids if s1["ranked"][q] and s1["ranked"][q][0] in pos}
        ag_map = ensemble_agreement(top1_idx, mats, qids)
        hy_map = hybrid_confidence(m_map, ag_map, alpha=a.hybrid_alpha)
        extra_curves["ensemble agreement"] = sweep(
            s1, rr, gt, subsets, default_taus(ag_map), a.top_k, a.weight, a.ms_pair, a.stage1_ms, seeds=0, conf=ag_map)
        extra_curves[f"hybrid (a={a.hybrid_alpha:g})"] = sweep(
            s1, rr, gt, subsets, default_taus(hy_map), a.top_k, a.weight, a.ms_pair, a.stage1_ms, seeds=0, conf=hy_map)

    meta = {k: getattr(a, k) for k in ("stage1", "rerank", "model_id", "top_k", "weight", "ms_pair", "stage1_ms",
                                       "seeds", "extra", "hybrid_alpha")}
    paths = write_outputs(rows, Path(a.out), meta, extra_curves=extra_curves or None)
    print(Path(a.out, "cascade.md").read_text(encoding="utf-8"))
    print("wrote", ", ".join(str(p) for p in paths))


if __name__ == "__main__":
    main()
