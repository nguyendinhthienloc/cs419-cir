"""Stage-2 re-rank with Qwen/Qwen3-VL-Reranker-2B (Apache-2.0) over a fused stage-1 run (outputs/<run>/stage1_fused.json).

Recipe from the model card's scripts/qwen3_vl_reranker.py, on the native transformers classes:
  system  "Judge whether the Document meets the requirements based on the Query and the Instruct provided. ..."
  user    "<Instruct>: {INSTRUCT}" "<Query>:" [ref image(s)] {instruction} "\\n<Document>:" [candidate image]
  score   h . (W_yes - W_no), h = backbone last hidden state at the last position (left padding);
          sigmoid of it is the card's score; we keep the raw log-odds and z-normalise per query.
Choices fixed in advance (no PinPoint labels): INSTRUCT below; two-reference queries label their images
"<img1>:" / "<img2>:" (matching PinPoint's instruction text); 196 visual tokens max per image (448 x 448);
fusion final = z(stage-1) + weight * z(rerank) on the top-k (cir.rerank.combine), default weight 1.0.
With --prune the token-embedding matrix is cut to the ids our prompts use (cir.vocab_prune); outputs are identical
(scripts/prune_vocab_check.py), and the parameter count drops from 2.13B to about 1.88B.

  python scripts/rerank_qwen3.py --run private-s03-stage1 --score --prune          # resumable; background job
  python scripts/rerank_qwen3.py --run private-s03-stage1 --write --out-run private-s03-optB
  python scripts/rerank_qwen3.py --run public-optB-stage1 --score --limit 100 --eval  # CIRR sanity check
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_pipeline import (CACHE, CODABENCH, SPLIT_DIRS, Pipeline, apply_overrides, load_config,  # noqa: E402
                          load_ground_truth, log)
from cir.config import OUTPUTS  # noqa: E402
from cir.data import load_image_index, load_queries  # noqa: E402

MODEL_ID = "Qwen/Qwen3-VL-Reranker-2B"
SYSTEM = ('Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
          'Note that the answer can only be "yes" or "no".')
INSTRUCT = "Given reference image(s) and a user request, retrieve images that satisfy the request."
TOKEN_PIXELS = 32 * 32


def build_messages(text: str, n_refs: int) -> list[dict]:
    """The card's format_mm_instruction for one (query, document) pair; images are placeholders."""
    q: list[dict] = [{"type": "text", "text": "<Query>:"}]
    for i in range(n_refs):
        if n_refs > 1:
            q.append({"type": "text", "text": f"<img{i + 1}>:"})
        q.append({"type": "image"})
    q.append({"type": "text", "text": text or "NULL"})
    content = ([{"type": "text", "text": "<Instruct>: " + INSTRUCT}] + q
               + [{"type": "text", "text": "\n<Document>:"}, {"type": "image"}])
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": content}]


class Qwen3VLReranker:
    def __init__(self, model_id: str = MODEL_ID, device: str = "cuda", max_image_tokens: int = 196,
                 min_image_tokens: int = 4, attn: str = "sdpa"):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id, padding_side="left")
        self.processor.tokenizer.padding_side = "left"
        self.min_pixels, self.max_pixels = min_image_tokens * TOKEN_PIXELS, max_image_tokens * TOKEN_PIXELS
        lm = Qwen3VLForConditionalGeneration.from_pretrained(model_id, dtype=self.dtype, attn_implementation=attn)
        vocab = self.processor.tokenizer.get_vocab()
        W = lm.lm_head.weight.data
        self.w = (W[vocab["yes"]] - W[vocab["no"]]).float().to(self.device)  # the card's score_linear
        self.tied = bool(getattr(lm.config, "tie_word_embeddings", False)
                         or getattr(getattr(lm.config, "text_config", None), "tie_word_embeddings", False))
        self.backbone = lm.model.to(self.device).eval()
        del lm
        self.pruner = None
        self.settings = {"model_id": model_id, "instruct": INSTRUCT, "max_image_tokens": max_image_tokens,
                         "min_image_tokens": min_image_tokens, "dtype": str(self.dtype), "img_labels": "<imgN>:"}

    def num_params(self) -> int:
        """Backbone (embeddings counted once, after pruning) + the yes-no score vector."""
        return sum(p.numel() for p in self.backbone.parameters()) + int(self.w.numel())

    def prune(self, keep: list[int]):
        from cir.vocab_prune import qwen3vl_prune
        self.pruner = qwen3vl_prune(self.backbone, keep)
        self.settings["vocab_kept"] = self.pruner.n_keep
        return self.pruner

    def prompt(self, text: str, n_refs: int) -> str:
        return self.processor.apply_chat_template(build_messages(text, n_refs), tokenize=False,
                                                  add_generation_prompt=True)

    def _resize(self, im):
        from eval_retriever import gme_fetch_resize
        return gme_fetch_resize(im, self.min_pixels, self.max_pixels, factor=32)

    def inputs(self, text: str, refs: list, cands: list) -> dict:
        """CPU processor inputs for one query against its candidates (safe to build in worker threads)."""
        p = self.prompt(text, len(refs))
        refs = [self._resize(r) for r in refs]
        flat = []
        for c in cands:
            flat += refs + [self._resize(c)]
        return dict(self.processor(text=[p] * len(cands), images=flat, padding=True, return_tensors="pt",
                                   size={"shortest_edge": self.min_pixels, "longest_edge": self.max_pixels}))

    def score(self, enc: dict) -> list[float]:
        import torch
        enc = {k: (v.to(self.device, self.dtype) if k == "pixel_values" else v.to(self.device)) for k, v in enc.items()}
        if self.pruner is not None:
            enc["input_ids"] = self.pruner.remap(enc["input_ids"])
        with torch.inference_mode():
            h = self.backbone(**enc, use_cache=False).last_hidden_state[:, -1].float()
        return (h @ self.w).cpu().tolist()


def prune_keep(processor, texts) -> list[int]:
    """Ids kept by --prune: cir.vocab_prune.keep_ids over the template pieces and every instruction."""
    from cir.vocab_prune import keep_ids
    pieces = [SYSTEM, "<Instruct>: " + INSTRUCT, "<Query>:", "\n<Document>:", "<img1>:", "<img2>:", "NULL",
              processor.apply_chat_template(build_messages("x", 2), tokenize=False, add_generation_prompt=True)]
    return keep_ids(processor.tokenizer, pieces + list(texts))


def cache_path(split: str, run: str, settings: dict) -> Path:
    key = hashlib.sha1(json.dumps({k: settings[k] for k in sorted(settings) if k != "vocab_kept"},
                                  sort_keys=True).encode()).hexdigest()[:8]
    return CACHE / "qwen3-vl-reranker-2b" / f"rerank_{split}_{run}_{key}.jsonl"


def read_cache(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
                out.setdefault(r["qid"], {}).update(zip(r["cands"], map(float, r["scores"])))
            except (ValueError, KeyError):
                continue  # a torn last line after a crash
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="stage-1 run under outputs/ (has stage1_fused.json)")
    ap.add_argument("--split", default=None, help="default: stage1_fused.json weights.split, else public")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--prune", action="store_true", help="prune the vocabulary (identical outputs, fewer params)")
    ap.add_argument("--limit", type=int, default=None, help="first N queries only")
    ap.add_argument("--max-image-tokens", type=int, default=196)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval", action="store_true", help="metrics for stage-1 vs re-ranked (needs gt)")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--out-run", default=None)
    a = ap.parse_args(argv)

    s1 = json.load(open(OUTPUTS / a.run / "stage1_fused.json"))
    split = a.split or (s1.get("weights") or {}).get("split") or "public"
    cfg = apply_overrides(load_config(), [f"split={split}", "vlm.model_id=Qwen/Qwen2-VL-2B-Instruct"])
    queries = load_queries(CODABENCH / SPLIT_DIRS[split] / "queries.csv")
    if a.limit:
        queries = queries[:a.limit]
    settings = {"model_id": MODEL_ID, "instruct": INSTRUCT, "max_image_tokens": a.max_image_tokens,
                "min_image_tokens": 4, "img_labels": "<imgN>:"}
    cpath = cache_path(split, a.run, settings)

    if a.score:
        import torch
        have = read_cache(cpath)
        todo = [q for q in queries if not all(c in have.get(q.qid, {}) for c in s1["ranked"][q.qid][:a.top_k])]
        log(f"rerank cache {cpath}: {len(queries) - len(todo)} queries done, {len(todo)} to score")
        if todo:
            store = Pipeline(cfg, f"{a.run}-rerank-q3", None, None).store()
            rr = Qwen3VLReranker(max_image_tokens=a.max_image_tokens)
            if a.prune:
                rr.prune(prune_keep(rr.processor, [q.text for q in queries]))
            log(f"reranker params {rr.num_params() / 1e9:.4f}B (tied lm_head: {rr.tied}); "
                f"prompt sample:\n{rr.prompt('make it red', 1)}")
            cpath.parent.mkdir(parents=True, exist_ok=True)

            def build(q):
                cands = s1["ranked"][q.qid][:a.top_k]
                return q, cands, rr.inputs(q.text, [store.get(r) for r in q.ref_ids], [store.get(c) for c in cands])

            t0, n_pairs = time.time(), 0
            torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
            with open(cpath, "a", encoding="utf-8") as f, cf.ThreadPoolExecutor(a.workers) as ex:
                futs, it = [], iter(todo)
                for _ in range(a.workers * 2):
                    q = next(it, None)
                    if q is not None:
                        futs.append(ex.submit(build, q))
                done = 0
                while futs:
                    q, cands, enc = futs.pop(0).result()
                    nxt = next(it, None)
                    if nxt is not None:
                        futs.append(ex.submit(build, nxt))
                    sc = rr.score(enc)
                    f.write(json.dumps({"qid": q.qid, "cands": cands, "scores": sc}) + "\n")
                    done += 1
                    n_pairs += len(cands)
                    if done % 50 == 0 or done == len(todo):
                        f.flush()
                        os.fsync(f.fileno())
                        dt = time.time() - t0
                        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0
                        log(f"reranked {done}/{len(todo)} queries, {1000 * dt / n_pairs:.1f} ms/pair, "
                            f"ETA {(len(todo) - done) * dt / done / 60:.0f} min, peak {peak:.2f} GiB")
        print("RERANK_Q3_DONE", flush=True)

    have = read_cache(cpath)
    from rerank_fused import rerank_lists
    if a.eval:
        from cir.metrics import evaluate
        gt, subsets = load_ground_truth(split)
        qs = [q.qid for q in queries if q.qid in gt and all(c in have.get(q.qid, {}) for c in s1["ranked"][q.qid][:a.top_k])]
        g = {q: gt[q] for q in qs}
        sub = {q: subsets[q] for q in qs if subsets and q in subsets} or None
        print(f"eval on {len(qs)} fully re-ranked queries")
        for w in (0.0, 0.5, 1.0, 2.0, 100.0):
            rk, _ = rerank_lists({"ranked": {q: s1["ranked"][q] for q in qs}, "scores": s1["scores"]}, have, a.top_k, w)
            m = evaluate(rk, g, sub)
            print(f"w={w:<5g} R@1={m['R@1']:.2f} R@5={m['R@5']:.2f} R@10={m['R@10']:.2f} mAP@10={m['mAP@10']:.2f}")

    if a.write:
        from cir.submission import submission_zip_name, validate_submission, write_submission
        rk, n = rerank_lists(s1, have, a.top_k, a.weight)
        all_q = load_queries(CODABENCH / SPLIT_DIRS[split] / "queries.csv")
        name = a.out_run or f"{a.run}-q3rr{a.top_k}-w{a.weight:g}"
        dst = OUTPUTS / name
        dst.mkdir(parents=True, exist_ok=True)
        zname = submission_zip_name(split, name)
        p = write_submission(rk, dst / "submission.csv", fmt="codabench", zip_name=zname,
                             manifest={"split": split, "run": name, "script": "rerank_qwen3.py", "stage1_run": a.run,
                                       "stage1_weights": s1.get("weights"), "top_k": a.top_k, "weight": a.weight,
                                       "reranker": settings, "rerank_cache": str(cpath),
                                       "n_reranked": n, "argv": sys.argv[1:] if argv is None else list(argv)})
        ids = [i for i, _ in load_image_index(CODABENCH / SPLIT_DIRS[split] / "images.csv")]
        print(f"re-ranked {n}/{len(rk)} queries; validation:", validate_submission(p, all_q, ids) or "OK")
        print("submission zip:", dst / zname)


if __name__ == "__main__":
    main()
