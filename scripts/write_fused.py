"""Write a fused (SigLIP block + extra retrievers) top-50 ranking as a Codabench submission plus a json with scores.

The SigLIP block (tw*caption + iw*ref + inw*instruction + cw*Combiner) and every extra source are z-normalised per
query and summed with --weights (first weight = SigLIP block, then one per --extra model), as in fuse_extra.py.
The json (stage1_fused.json) feeds scripts/rerank_fused.py.

  python scripts/write_fused.py --run public-fused-ft --siglip-weights 1,0,3,5 \
      --extra bge-vl-large-ft bge-vl-base-ft --weights 1,1.25,1.25
  python scripts/write_fused.py --run public-q3emb --siglip-weights 0,0,3,5 \
      --extra qwen3-vl-emb-2b bge-vl-large-ft bge-vl-base-ft --weights 1,1.5,1.5,1.5
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fuse_extra import (CODABENCH, REPO, SPLIT_DIRS, Extra, SigLIPBase, apply_overrides,  # noqa: E402
                        load_config, load_ground_truth, load_image_index, load_queries, mask_refs,
                        weighted_sum, znorm_rows)
from cir.config import OUTPUTS  # noqa: E402
from cir.metrics import evaluate  # noqa: E402
from cir.submission import validate_submission, write_submission  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="public-fused-ft")
    ap.add_argument("--siglip-weights", default="1,0,3,5", help="tw,iw,inw,cw inside the SigLIP block")
    ap.add_argument("--extra", nargs="+", default=["bge-vl-large-ft", "bge-vl-base-ft"])
    ap.add_argument("--weights", default="1,1.25,1.25", help="SigLIP block weight, then one per --extra")
    ap.add_argument("--no-base", action="store_true", help="drop the SigLIP block (weights then cover --extra only)")
    ap.add_argument("--override", nargs="+", default=["vlm.model_id=Qwen/Qwen2-VL-2B-Instruct"])
    ap.add_argument("--k", type=int, default=50)
    a = ap.parse_args(argv)

    cfg = apply_overrides(load_config(str(REPO / "configs" / "default.yaml")), a.override)
    split = cfg.get("split", "public")
    queries = load_queries(CODABENCH / SPLIT_DIRS[split] / "queries.csv")
    corpus_ids = [i for i, _ in load_image_index(CODABENCH / SPLIT_DIRS[split] / "images.csv")]
    pos = {c: j for j, c in enumerate(corpus_ids)}
    sw = tuple(float(x) for x in a.siglip_weights.split(","))
    w = tuple(float(x) for x in a.weights.split(","))
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    sources = [] if a.no_base else [SigLIPBase(cfg, split, corpus_ids, sw, device=device)]
    sources += [Extra(e, split, corpus_ids) for e in a.extra]
    if len(w) != len(sources):
        raise SystemExit(f"--weights has {len(w)} values for {len(sources)} sources")
    missing = [q.qid for q in queries if not all(s.has(q) for s in sources)]
    if missing:
        raise SystemExit(f"{len(missing)} queries lack a cached embedding in some source (e.g. {missing[:3]})")
    ranked, scores = {}, {}
    for s in range(0, len(queries), 512):
        qs = queries[s:s + 512]
        qids = [q.qid for q in qs]
        S = mask_refs(weighted_sum([znorm_rows(src.scores(qids)) for src in sources], w), qs, pos)
        for r, q in enumerate(qs):
            top = [j for j in np.argsort(-S[r], kind="stable")[:a.k] if np.isfinite(S[r, j])]
            ranked[q.qid] = [corpus_ids[j] for j in top]
            scores[q.qid] = [float(S[r, j]) for j in top]
    out = OUTPUTS / a.run
    out.mkdir(parents=True, exist_ok=True)
    gt, subsets = load_ground_truth(split)
    if gt:
        m = evaluate(ranked, gt, subsets)
        print({k: round(v, 2) for k, v in m.items() if not k.startswith("Rfrac")})
        json.dump(m, open(out / "metrics.json", "w"), indent=1)
    p = write_submission(ranked, out / "submission.csv", fmt="codabench")
    print("validation:", validate_submission(p, queries, corpus_ids) or "OK")
    W = {"siglip": None if a.no_base else sw, "extra": a.extra, "w": w}
    json.dump({"weights": W, "ranked": ranked, "scores": scores}, open(out / "stage1_fused.json", "w"))
    print("wrote", out)


if __name__ == "__main__":
    main()
