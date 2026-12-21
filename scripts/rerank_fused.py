"""VLM re-rank of the fused stage-1 lists (outputs/<run>/stage1_fused.json from scripts/write_fused.py).

Scores the top-k candidates of every query with the Qwen VLM yes/no re-ranker (same JSONL cache as
run_pipeline's rerank stage, so pairs already scored are reused), then re-sorts the top-k by
combine(stage1, rerank, weight). With --eval it grids the weight on the queries scored so far.

  python scripts/rerank_fused.py --score            # score pairs (resumable; run in background)
  python scripts/rerank_fused.py --eval             # weight grid on queries whose top-k is fully scored
  python scripts/rerank_fused.py --write --weight W # write submission (unscored queries keep stage-1 order)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_pipeline import (CODABENCH, REPO, SPLIT_DIRS, CachePaths, apply_overrides, load_config,  # noqa: E402
                          load_ground_truth, read_rerank)
from cir.config import OUTPUTS  # noqa: E402
from cir.data import load_image_index, load_queries  # noqa: E402
from cir.metrics import evaluate, selection_score  # noqa: E402
from cir.rerank import combine  # noqa: E402
from cir.submission import submission_zip_name, validate_submission, write_submission  # noqa: E402


def rerank_lists(s1: dict, have: dict, top_k: int, weight: float) -> tuple[dict, int]:
    out, n = {}, 0
    for qid, ids in s1["ranked"].items():
        sc = s1["scores"][qid]
        head = ids[:top_k]
        h = have.get(qid, {})
        if head and all(c in h for c in head):
            comb = combine(np.asarray([sc[:len(head)]]), np.asarray([[h[c] for c in head]]), weight)[0]
            order = np.argsort(-comb, kind="stable")
            out[qid] = [head[i] for i in order] + ids[len(head):]
            n += 1
        else:
            out[qid] = list(ids)
    return out, n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="public-fused-bge")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--weights", default="0,0.25,0.5,0.75,1,1.5,2,3,5")
    ap.add_argument("--override", nargs="+", default=["vlm.model_id=Qwen/Qwen2-VL-2B-Instruct"])
    a = ap.parse_args(argv)

    cfg = apply_overrides(load_config(str(REPO / "configs" / "default.yaml")), a.override)
    split = cfg.get("split", "public")
    p = CachePaths(cfg, split)
    out_dir = OUTPUTS / a.run
    s1 = json.load(open(out_dir / "stage1_fused.json"))
    queries = load_queries(CODABENCH / SPLIT_DIRS[split] / "queries.csv")

    if a.score:
        from run_pipeline import Pipeline
        from cir.rerank import rerank
        done = read_rerank(p.rerank, p.vlm_id)
        todo = [q for q in queries if not all(c in done.get(q.qid, {}) for c in s1["ranked"][q.qid][:a.top_k])]
        print(f"rerank: {len(queries) - len(todo)} queries already scored, {len(todo)} to score", flush=True)
        if todo:
            pipe = Pipeline(cfg, a.run + "-rerank", None, None)
            vlm, store = pipe.vlm(), pipe.store()
            stats: dict = {}
            rerank(vlm, todo, [s1["ranked"][q.qid][:a.top_k] for q in todo], store, p.rerank,
                   batch_size=a.batch, stats=stats, max_pixels=int(cfg["rerank"].get("max_pixels", 200704)))
            print("rerank stats:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in stats.items()})
        print("RERANK_FUSED_DONE", flush=True)

    have = read_rerank(p.rerank, p.vlm_id)
    gt, subsets = load_ground_truth(split)

    if a.eval:
        full = {q for q, ids in s1["ranked"].items() if all(c in have.get(q, {}) for c in ids[:a.top_k])}
        qs = [q for q in s1["ranked"] if q in full and q in gt]
        print(f"eval on {len(qs)} queries with all top-{a.top_k} scored")
        g = {q: gt[q] for q in qs}
        sub = {q: subsets[q] for q in qs if q in subsets} if subsets else None
        for w in [float(x) for x in a.weights.split(",")]:
            rk, _ = rerank_lists({"ranked": {q: s1["ranked"][q] for q in qs}, "scores": s1["scores"]}, have, a.top_k, w)
            m = evaluate(rk, g, sub)
            print(f"w={w:<5g} R@1={m['R@1']:.2f} R@5={m['R@5']:.2f} R@10={m['R@10']:.2f} R@50={m['R@50']:.2f} "
                  f"mAP@10={m['mAP@10']:.2f} Rsub@1={m.get('Rsub@1', float('nan')):.2f} "
                  f"score={selection_score(m):.2f}")

    if a.write:
        rk, n = rerank_lists(s1, have, a.top_k, a.weight)
        dst = out_dir.parent / f"{a.run}-rr{a.top_k}-w{a.weight:g}"
        dst.mkdir(parents=True, exist_ok=True)
        if gt:
            m = evaluate(rk, gt, subsets)
            print({k: round(v, 2) for k, v in m.items() if not k.startswith("Rfrac")})
            json.dump(m, open(dst / "metrics.json", "w"), indent=1)
        zname = submission_zip_name(split, dst.name)
        sp = write_submission(rk, dst / "submission.csv", fmt="codabench", zip_name=zname,
                              manifest={"split": split, "run": dst.name, "script": "rerank_fused.py",
                                        "top_k": a.top_k, "weight": a.weight, "stage1_run": a.run})
        print("submission zip:", dst / zname)
        ids = [i for i, _ in load_image_index(CODABENCH / SPLIT_DIRS[split] / "images.csv")]
        print(f"re-ranked {n}/{len(rk)} queries; validation:", validate_submission(sp, queries, ids) or "OK",
              "->", dst)


if __name__ == "__main__":
    main()
