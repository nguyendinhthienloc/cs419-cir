r"""Train the Combiner head (cir/combiner.py) on frozen SigLIP2 features of CIRR train.

    python scripts/train_combiner.py [--config configs/default.yaml] [--override k=v ...]
        [--epochs 30] [--lr 1e-4] [--wd 1e-2] [--batch 256] [--hidden 2048] [--seed 0] [--device cuda]
        [--select-on train-dev|val] [--dev-frac 0.05] [--limit-train N]

Inputs (written by scripts/embed_train.py and run_pipeline.py; no model is loaded):
  cache/<retriever>/index_train.npz, instr_emb_train.npy       CIRR train gallery + instructions
  data/codabench/train-data/{queries,gt}.csv                    train triplets
  cache/<retriever>/index_public.npz, instr_emb_public.npy      CIRR val (public) features, for validation
  $CIR_ROOT/data/cirr_official/cap.rc2.val.json                 val answers + Recall_subset sets
Output: cache/combiner/<retriever>/combiner.pt + combiner.json (config, params, best epoch, metrics, history).

Loss: InfoNCE of the Combiner query against the FULL train gallery (every train image is a negative, so in-batch
targets and hard negatives are all included), the query's reference image masked out, learnable logit scale
(init 100, clamped <= 100). AdamW, cosine schedule, bf16 autocast on CUDA.

Model selection: --select-on train-dev (default) uses 5% of CIRR *train* queries held out by reference image
(no reference image is shared with the training part). --select-on val picks the epoch on CIRR val, which is the
public leaderboard split: mild tuning on the reported split. Both are printed every epoch.
Selection score = mean(R@1, R@5, R@10[, Rsub@1]).
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_pipeline import (CACHE, CODABENCH, DATA, REPO, CachePaths, apply_overrides, load_emb,  # noqa: E402
                          load_ground_truth, log, ref_embeddings, subset_ranks, tag, write_json)
from cir.config import load_config  # noqa: E402
from cir.data import Query, load_cirr_official, load_gt, load_image_index, load_queries  # noqa: E402
from cir.metrics import evaluate, recall_subset_at_k, selection_score  # noqa: E402
from cir.retrieve import retrieve_chunked  # noqa: E402

COLS = ["R@1", "R@5", "R@10", "R@50", "Rsub@1"]


# ----------------------------------------------------------------------------- data

@dataclass
class EvalSet:
    """Queries with reference (r) and instruction (t) embeddings, a gallery, and ground truth."""
    queries: list[Query]
    r: np.ndarray                 # [Q, D] unit-norm mean reference embedding
    t: np.ndarray                 # [Q, D] instruction embedding
    gallery: np.ndarray           # [N, D]
    gallery_ids: list[str]
    gt: dict[str, list[str]]
    subsets: dict[str, list[str]] | None = None


@dataclass
class TrainSet:
    queries: list[Query]
    r: np.ndarray                 # [Q, D]
    t: np.ndarray                 # [Q, D]
    target: np.ndarray            # [Q] gallery row of the (first) positive
    gallery: np.ndarray           # [N, D]
    gallery_ids: list[str]
    gt: dict[str, list[str]]
    mask: list[list[int]] = field(default_factory=list)  # per query: gallery rows excluded from the softmax

    def subset(self, idx) -> "TrainSet":
        idx = list(idx)
        return TrainSet([self.queries[i] for i in idx], self.r[idx], self.t[idx], self.target[idx],
                        self.gallery, self.gallery_ids, {self.queries[i].qid: self.gt[self.queries[i].qid] for i in idx},
                        [self.mask[i] for i in idx])

    def as_eval(self) -> EvalSet:
        return EvalSet(self.queries, self.r, self.t, self.gallery, self.gallery_ids, self.gt)


def build_train_set(queries: list[Query], gt: dict[str, list[str]], gallery_ids: list[str], gallery: np.ndarray,
                    instr: dict[str, np.ndarray], instr_txt: dict[str, str]) -> tuple[TrainSet, dict]:
    """Keep queries whose reference(s), target and instruction embedding are all available."""
    pos = {i: n for n, i in enumerate(gallery_ids)}
    keep, drop = [], {"no_gt": 0, "missing_image": 0, "missing_instr": 0}
    for q in queries:
        g = gt.get(q.qid)
        if not g:
            drop["no_gt"] += 1
        elif not q.ref_ids or any(r not in pos for r in q.ref_ids) or g[0] not in pos:
            drop["missing_image"] += 1
        elif q.qid not in instr or instr_txt.get(q.qid) != q.text:
            drop["missing_instr"] += 1
        else:
            keep.append(q)
    if not keep:
        raise SystemExit(f"no usable train queries ({drop})")
    gallery = np.asarray(gallery, np.float32)
    r = ref_embeddings(keep, gallery_ids, gallery)
    t = np.stack([instr[q.qid] for q in keep]).astype(np.float32)
    target = np.array([pos[gt[q.qid][0]] for q in keep], np.int64)
    # mask the reference(s) and any extra positives (never treat a positive as a negative)
    mask = [sorted({pos[x] for x in q.ref_ids} | {pos[x] for x in gt[q.qid][1:] if x in pos}) for q in keep]
    ts = TrainSet(keep, r, t, target, gallery, list(gallery_ids), {q.qid: gt[q.qid] for q in keep}, mask)
    return ts, drop


def split_by_reference(queries: list[Query], frac: float, seed: int) -> tuple[list[int], list[int]]:
    """(train rows, dev rows): whole reference-image groups go to dev until it holds >= frac of the queries,
    so no reference image appears on both sides."""
    if frac <= 0:
        return list(range(len(queries))), []
    groups: dict[tuple, list[int]] = {}
    for i, q in enumerate(queries):
        groups.setdefault(tuple(sorted(q.ref_ids)), []).append(i)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    dev, want = [], frac * len(queries)
    for j in rng.permutation(len(keys)):
        if len(dev) >= want:
            break
        dev.extend(groups[keys[j]])
    dev_set = set(dev)
    return [i for i in range(len(queries)) if i not in dev_set], sorted(dev)


# ----------------------------------------------------------------------------- evaluation

def eval_queries(C: np.ndarray, es: EvalSet, k: int = 50) -> dict[str, float]:
    """Metrics of query embeddings C against es.gallery (reference images masked; Rsub if subsets)."""
    zeros = np.zeros_like(C)
    top, _ = retrieve_chunked(C, zeros, es.gallery, es.queries, es.gallery_ids, k, chunk=1024,
                              text_weight=1.0, image_weight=0.0)
    ranked = {q.qid: ids for q, ids in zip(es.queries, top)}
    gt = {q.qid: es.gt[q.qid] for q in es.queries if q.qid in es.gt}
    m = evaluate(ranked, gt)
    if es.subsets:
        sr = subset_ranks(C, zeros, es.gallery, es.gallery_ids, es.queries, es.subsets,
                          text_weight=1.0, image_weight=0.0)
        m.update(recall_subset_at_k(sr, gt, es.subsets))
    m["score"] = selection_score(m)
    return m


def evaluator(es: EvalSet) -> Callable:
    return lambda model: eval_queries(model.encode_queries(es.r, es.t), es)


# ----------------------------------------------------------------------------- training

def train(model, ts: TrainSet, evals: dict[str, Callable], *, epochs: int = 30, lr: float = 1e-4,
          wd: float = 1e-2, batch: int = 256, seed: int = 0, device: str = "cpu", select_on: str = "train-dev",
          on_best: Callable | None = None, verbose: bool = True) -> dict:
    """Full-gallery InfoNCE. evals: {name: model -> metrics}; select_on must be one of them.
    Returns {history, best_epoch, best, best_state, train_seconds, peak_gpu_mem_gb}."""
    import torch
    import torch.nn.functional as F

    if select_on not in evals:
        raise SystemExit(f"--select-on {select_on}: no such evaluation set (have {list(evals)})")
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    cuda = dev.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(dev)
    model = model.to(dev)
    G = torch.as_tensor(ts.gallery, dtype=torch.float32, device=dev)            # [N, D]
    R = torch.as_tensor(ts.r, dtype=torch.float32, device=dev)
    T = torch.as_tensor(ts.t, dtype=torch.float32, device=dev)
    Y = torch.as_tensor(ts.target, dtype=torch.long, device=dev)
    width = max(1, max(len(m) for m in ts.mask))
    M = torch.full((len(ts.mask), width), -1, dtype=torch.long)
    for i, m in enumerate(ts.mask):
        M[i, :len(m)] = torch.as_tensor(m, dtype=torch.long)
    M = M.to(dev)

    max_scale = math.log(100.0)
    logit_scale = torch.nn.Parameter(torch.tensor(max_scale, device=dev))
    opt = torch.optim.AdamW([{"params": model.parameters(), "weight_decay": wd},
                             {"params": [logit_scale], "weight_decay": 0.0}], lr=lr)
    n = len(ts.queries)
    steps_per_epoch = max(1, math.ceil(n / batch))
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    gen = torch.Generator().manual_seed(seed)

    def run_evals(ep):
        return {name: fn(model) for name, fn in evals.items()}

    def row(ep, loss, sec, m):
        parts = [f"{ep:>3}", f"{loss:7.4f}" if loss == loss else "      -", f"{logit_scale.exp().item():6.1f}"]
        for name in evals:
            mm = m[name]
            parts.append(" ".join(f"{mm.get(c, float('nan')):6.2f}" for c in COLS) + f" {mm['score']:6.2f}")
        parts.append(f"{sec:6.1f}")
        return " | ".join(parts)

    if verbose:
        sub = " ".join(f"{c:>6}" for c in COLS) + f" {'score':>6}"
        log("  ep |    loss |  scale | " + " | ".join(f"{name}: {sub}" for name in evals) + " |    sec")
    hist = []
    m0 = run_evals(0)
    hist.append({"epoch": 0, "loss": None, **{k: v for k, v in m0.items()}})
    if verbose:
        log(row(0, float("nan"), 0.0, m0))
    best, best_ep, best_state, best_metrics = -1.0, 0, None, m0
    t_train = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(n, generator=gen).to(dev)
        tot, cnt = 0.0, 0
        for s in range(0, n, batch):
            b = perm[s:s + batch]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cuda):
                q = model(R[b], T[b])
            logits = logit_scale.exp() * (q.float() @ G.T)                        # [B, N] fp32
            mb = M[b]
            valid = mb >= 0
            rows = torch.arange(len(b), device=dev)[:, None].expand_as(mb)[valid]
            logits = logits.index_put((rows, mb[valid]), torch.tensor(float("-inf"), device=dev))
            loss = F.cross_entropy(logits, Y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                logit_scale.clamp_(max=max_scale)
            tot += loss.item() * len(b)
            cnt += len(b)
        if cuda:
            torch.cuda.synchronize()
        t_train += time.time() - t0
        m = run_evals(ep)
        sec = time.time() - t0
        hist.append({"epoch": ep, "loss": tot / cnt, "logit_scale": logit_scale.exp().item(),
                     "lr": sched.get_last_lr()[0], "seconds": round(sec, 2), **m})
        if verbose:
            log(row(ep, tot / cnt, sec, m))
        if m[select_on]["score"] > best:
            best, best_ep, best_metrics = m[select_on]["score"], ep, m
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            if on_best is not None:
                on_best(model, ep, m)
    peak = torch.cuda.max_memory_allocated(dev) / 1024**3 if cuda else 0.0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return {"history": hist, "best_epoch": best_ep, "best": best_metrics, "best_state": best_state,
            "train_seconds": round(t_train, 1), "peak_gpu_mem_gb": round(peak, 3),
            "logit_scale": logit_scale.exp().item()}


# ----------------------------------------------------------------------------- CLI

def default_paths(cfg: dict) -> dict[str, Path]:
    tr, pub = CachePaths(cfg, "train"), CachePaths(cfg, "public")
    return {
        "train_index": tr.index, "train_instr": tr.instr_emb,
        "train_queries": CODABENCH / "train-data" / "queries.csv", "train_gt": CODABENCH / "train-data" / "gt.csv",
        "val_index": pub.index, "val_instr": pub.instr_emb,
        "val_queries": CODABENCH / "public-inputs" / "queries.csv",
        "val_images": CODABENCH / "public-inputs" / "images.csv",
        "val_official": DATA / "cirr_official" / "cap.rc2.val.json",
        "out": CACHE / "combiner" / tag(cfg["retriever"]["model_id"]) / "combiner.pt",
    }


def load_val(p: dict[str, Path]) -> EvalSet | None:
    from cir.index import load_index
    if not p["val_index"].exists():
        log(f"WARNING: no val index {p['val_index']}: val metrics skipped")
        return None
    instr, txt = load_emb(p["val_instr"])
    queries = load_queries(p["val_queries"])
    if p["val_official"].exists():
        gt, subsets = load_cirr_official(p["val_official"])
    else:
        gt, subsets = load_ground_truth("public")
    if not gt:
        log("WARNING: no val ground truth: val metrics skipped")
        return None
    ids_all, emb_all = load_index(p["val_index"])
    pos = {i: n for n, i in enumerate(ids_all)}
    corpus_ids = [i for i, _ in load_image_index(p["val_images"]) if i in pos]
    gallery = emb_all[[pos[i] for i in corpus_ids]].astype(np.float32)
    ok = [q for q in queries if q.qid in gt and q.qid in instr and txt.get(q.qid) == q.text]
    if not ok:
        log(f"WARNING: no cached val instruction embeddings in {p['val_instr']}: val metrics skipped "
            f"(run run_pipeline --stages retrieve on the public split first)")
        return None
    if len(ok) < sum(q.qid in gt for q in queries):
        log(f"WARNING: val instruction embeddings cover {len(ok)}/{len(queries)} queries; validating on those")
    r = ref_embeddings(ok, corpus_ids, gallery)  # same lookup run_pipeline uses for ref_emb_public.npy
    t = np.stack([instr[q.qid] for q in ok]).astype(np.float32)
    return EvalSet(ok, r, t, gallery, corpus_ids, {q.qid: gt[q.qid] for q in ok}, subsets)


def main(argv=None, paths: dict | None = None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "default.yaml"))
    ap.add_argument("--override", nargs="+", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    ap.add_argument("--limit-train", type=int, default=None, help="only the first N training queries (smoke runs)")
    ap.add_argument("--dev-frac", type=float, default=0.05, help="share of train queries held out as train-dev")
    ap.add_argument("--dev-seed", type=int, default=0, help="seed of the train-dev split (kept fixed across --seed)")
    ap.add_argument("--select-on", default="train-dev", choices=["train-dev", "val"])
    ap.add_argument("--no-val", action="store_true", help="skip CIRR val evaluation")
    ap.add_argument("--out", default=None, help="checkpoint path (default cache/combiner/<retriever>/combiner.pt)")
    a = ap.parse_args(argv)

    import torch
    from cir.combiner import Combiner
    from cir.index import load_index

    cfg = apply_overrides(load_config(a.config), [x for g in a.override for x in g])
    p = {**default_paths(cfg), **(paths or {})}
    if a.out:
        p["out"] = Path(a.out)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    for k in ("train_index", "train_instr"):
        if not Path(p[k]).exists():
            raise SystemExit(f"missing {p[k]}: run scripts/embed_train.py first")

    gal_ids, gal = load_index(p["train_index"])
    instr, txt = load_emb(Path(p["train_instr"]))
    ts, drop = build_train_set(load_queries(p["train_queries"]), load_gt(p["train_gt"]), gal_ids, gal, instr, txt)
    tr_idx, dev_idx = split_by_reference(ts.queries, a.dev_frac, a.dev_seed)
    if a.limit_train:
        tr_idx = tr_idx[: a.limit_train]
    train_set = ts.subset(tr_idx)
    evals: dict[str, Callable] = {}
    if dev_idx:
        evals["train-dev"] = evaluator(ts.subset(dev_idx).as_eval())
    val = None if a.no_val else load_val(p)
    if val is not None:
        evals["val"] = evaluator(val)
    log(f"train: {len(train_set.queries)} queries, train-dev {len(dev_idx)}, gallery {len(gal_ids)}, "
        f"dropped {drop}; val: {len(val.queries) if val else 0} queries; device={device}; select on {a.select_on}")

    model = Combiner(dim=gal.shape[1], hidden=a.hidden, dropout=a.dropout)
    n_params = model.count_params()
    log(f"combiner: {n_params:,} params (dim {gal.shape[1]}, hidden {a.hidden})")
    config = {k: v for k, v in vars(a).items() if k not in ("override", "config")}
    config.update(retriever=cfg["retriever"]["model_id"], model=model.config())
    out = Path(p["out"])

    def meta(ep, m, extra=None):
        return {"config": config, "params": n_params, "best_epoch": ep, "select_on": a.select_on,
                "metrics": m, "n_train": len(train_set.queries), "n_train_dev": len(dev_idx),
                "n_val": len(val.queries) if val else 0, "gallery_n": len(gal_ids), "dropped": drop,
                **(extra or {})}

    def on_best(model, ep, m):  # checkpoint on every improvement (survives a Colab disconnect)
        model.save(out, meta(ep, m, {"final": False}))

    res = train(model, train_set, evals, epochs=a.epochs, lr=a.lr, wd=a.wd, batch=a.batch, seed=a.seed,
                device=device, select_on=a.select_on, on_best=on_best)
    info = meta(res["best_epoch"], res["best"], {
        "final": True, "train_seconds": res["train_seconds"], "peak_gpu_mem_gb": res["peak_gpu_mem_gb"],
        "logit_scale": res["logit_scale"], "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None})
    model.save(out, info)
    write_json(out.with_suffix(".json"), {**info, "checkpoint": str(out), "history": res["history"]})
    b = res["best"]
    log(f"best epoch {res['best_epoch']} (select on {a.select_on}): "
        + "; ".join(f"{name} " + " ".join(f"{c}={b[name][c]:.2f}" for c in COLS if c in b[name]) for name in b))
    log(f"train {res['train_seconds']:.0f}s, peak GPU {res['peak_gpu_mem_gb']} GiB -> {out}")
    return res


if __name__ == "__main__":
    main()
