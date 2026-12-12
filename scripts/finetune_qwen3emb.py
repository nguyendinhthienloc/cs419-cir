r"""Query-side LoRA fine-tune of Qwen3-VL-Embedding-2B for composed image retrieval, then cache it for fuse_extra.

    python scripts/finetune_qwen3emb.py --train-images-root /content/cirr_train
        [--train-sets cirr fiq] [--images-root fiq=/content/fiq ...] [--set-weights cirr=0.7 fiq=0.3]
        [--epochs 2] [--batch 32] [--micro-batch 32] [--lr 1e-4] [--warmup 0.05] [--tau 0.03 | --learn-temp]
        [--lora-r 16] [--lora-alpha 32] [--lora-dropout 0.05] [--lora-vision] [--eval-every 300]
        [--workers 8] [--seed 0] [--dev-frac 0.05] [--dev-seed 0] [--no-caches]

Model: Qwen/Qwen3-VL-Embedding-2B through eval_retriever.Qwen3VLEmbEncoder, so prompts, pixel budget (<= 320
visual tokens), right padding, last-token pooling and L2 norm are EXACTLY the inference path:
    query  = embed(system = the MMEB-V2 CIRR instruction, user = reference image(s) + modification text)
    target = embed(system = "Represent the user's input.", user = target image)   <- BASE model, frozen
Only the query side is trained: a peft LoRA (default r=16, alpha=32, dropout 0.05) on the LLM attention + MLP
projections (q/k/v/o/gate/up/down of every decoder layer; --lora-vision adds the vision blocks' qkv/proj/fc1/fc2).
The gallery/target embeddings come from the base model with no adapter, computed ONCE and cached, so the
fine-tuned model's gallery cache is byte-identical to the base model's index_public.npz.

Loss: InfoNCE of each query against its set's FULL frozen target bank (CIRR train: 16,939 images), the query's
reference image(s) and any extra positives masked. Because the targets are frozen there are no in-batch terms:
the loss is a sum of per-query terms, so gradient accumulation (--micro-batch) is exactly a larger batch.
Temperature: fixed tau = 0.03 by default (--tau). With a frozen bank a learnable scale can lower the loss just by
sharpening the softmax without changing any ranking (our Combiner's learnable scale runs to its 100 = 1/0.01
clamp); a fixed, moderately sharp tau keeps the LoRA's gradient on the hard negatives. --learn-temp makes
1/tau learnable (clamped to <= 100) for comparison.
Optimiser: AdamW on the LoRA weights (weight decay --wd, default 0), linear warmup + cosine decay, grad clip 1.0,
bf16 weights (the adapter itself is kept in fp32 by peft), gradient checkpointing on (--no-grad-ckpt to disable).

Data (as finetune_bgevl): CIRR = Codabench train-data CSVs, images under --train-images-root/<images.csv location>;
extra sets data/extra/<name>/{queries,gt,images}.csv, images under --images-root <name>=DIR. Each micro-batch
comes from ONE set, drawn with probability --set-weights (default proportional to size); each set's targets come
from its own bank (all images of its images.csv). Images are decoded and run through the processor in DataLoader
workers. Target banks are cached under cache/Qwen__Qwen3-VL-Embedding-2B/index_train-<set>.npz (same format and
gallery settings as eval_retriever's index_public.npz, which is reused for CIRR val).

Selection: 5% of CIRR train queries held out by reference image (train_combiner.split_by_reference, --dev-frac
0.05, --dev-seed 0: the Combiner's split). Evaluated before training (step 0, zero-shot), every --eval-every
optimiser steps and at the end of every epoch: train-dev R@1/5/10/50 against the CIRR train bank, and CIRR val
R@1/5/10/50, mAP@10, Rsub@1 against the cached val gallery. The adapter with the best train-dev --select metric
(default R@1) is kept; val is only reported.

Outputs:
  $CIR_ROOT/cache/finetuned/qwen3-vl-emb-2b-lora/   adapter_model.safetensors + adapter_config.json (best eval,
                                                    written on every improvement) + finetune.json (config,
                                                    history, LoRA param count, seconds, peak GPU memory)
  then eval_retriever --model qwen3-vl-emb-2b-ft writes cache/qwen3-vl-emb-2b-ft/{index_public.npz (copied from
  the base model's cache), cq_emb_public.npy}, so `fuse_extra.py --extra qwen3-vl-emb-2b-ft` works.

Smoke test without CIRR train images (local): --train-source val trains on (a few) val queries with the val images
from parquet; this LEAKS val, so use it only to check the code runs, with --out elsewhere and --no-caches, and
delete the output afterwards.
"""
from __future__ import annotations

import argparse
import io
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

if os.name == "nt":  # local dev box: keep model weights off the (full) system drive
    os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent.parent / "cache" / "hf"))
# transformers 5.x "hub kernels" (on by default when the `kernels` package is installed): model.train() re-kernelizes
# layers with code fetched from the Hub (liger, needs triton). Off: plain torch layers, as the base gallery cache.
os.environ.setdefault("USE_HUB_KERNELS", "0")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_pipeline import CACHE, CODABENCH, DATA, gpu_name, read_json, tag, write_json  # noqa: E402
from cir.data import Query, load_cirr_official, load_gt, load_queries  # noqa: E402
from cir.metrics import evaluate, selection_score  # noqa: E402
import eval_retriever as er  # noqa: E402
from finetune_bgevl import (Bank, MixedBatches, folder_bank, parse_kv, set_dir, set_probs, usable,  # noqa: E402
                            val_bank)

GIB = 1024 ** 3
BASE_NAME, FT_NAME = "qwen3-vl-emb-2b", "qwen3-vl-emb-2b-ft"
BASE_ID = er.MODELS[BASE_NAME][0]
LLM_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
VISION_TARGETS = ("qkv", "proj", "linear_fc1", "linear_fc2")
DEV_COLS = ["R@1", "R@5", "R@10", "R@50"]
VAL_COLS = ["R@1", "R@5", "R@10", "R@50", "mAP@10", "Rsub@1"]


def log(msg: str):
    print(f"[finetune_qwen3emb] {msg}", flush=True)


# ----------------------------------------------------------------------------- LoRA + loss (unit-tested)

def lora_target_regex(vision: bool = False) -> str:
    """peft target_modules regex (full match on module names): the decoder's attention + MLP projections;
    with vision=True also the vision blocks' qkv/proj/fc1/fc2 (not the mergers)."""
    pats = [r".*language_model\.layers\.\d+\.(self_attn|mlp)\.(" + "|".join(LLM_TARGETS) + ")"]
    if vision:
        pats.append(r".*visual\.blocks\.\d+\.(attn|mlp)\.(" + "|".join(VISION_TARGETS) + ")")
    return "|".join(f"(?:{p})" for p in pats)


def apply_lora(model, r: int = 16, alpha: int = 32, dropout: float = 0.05, vision: bool = False):
    """Inject a LoRA adapter into `model` IN PLACE (its type and .model stay the same); everything else frozen.
    Returns (PeftModel wrapper, param counts)."""
    from peft import LoraConfig, get_peft_model
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                     target_modules=lora_target_regex(vision))
    pm = get_peft_model(model, cfg)
    lora = {n: p.numel() for n, p in pm.named_parameters() if p.requires_grad}
    if not lora or any("lora_" not in n for n in lora):
        raise RuntimeError(f"unexpected trainable parameters: {[n for n in lora if 'lora_' not in n][:5]}")
    counts = {"lora": sum(lora.values()),
              "lora_vision": sum(v for n, v in lora.items() if ".visual." in n),
              "lora_modules": sum(1 for n in lora if n.endswith("lora_A.default.weight")),
              "base": sum(p.numel() for n, p in pm.named_parameters() if "lora_" not in n)}
    counts["total"] = counts["base"] + counts["lora"]
    return pm, counts


def bank_info_nce(q, bank, labels, mask_rows, mask_cols, scale):
    """Per-query InfoNCE (reduction='none') of unit queries q [B, D] against the frozen bank [N, D] (unit rows).
    labels [B]: bank row of each query's positive. (mask_rows[k], mask_cols[k]) cells are set to -inf (reference
    images, extra positives); a masked label would be a bug, so it raises."""
    import torch
    import torch.nn.functional as F
    logits = scale * (q.float() @ bank.float().T)
    if len(mask_rows):
        if bool((labels[mask_rows] == mask_cols).any()):
            raise ValueError("a positive is masked")
        logits = logits.index_put((mask_rows, mask_cols), torch.tensor(float("-inf"), device=logits.device))
    return F.cross_entropy(logits, labels, reduction="none")


# ----------------------------------------------------------------------------- data

def open_rgb(src):
    from PIL import Image
    with Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src) as im:
        return im.convert("RGB")


@dataclass
class QSet:
    """Training/eval queries of one set + its image bank (sources) + frozen bank embeddings."""
    name: str
    queries: list[Query]
    gt: dict[str, list[str]]
    bank: Bank
    emb: np.ndarray | None = None   # [N, D] float32, base model, gallery prompt

    def rows(self, q: Query) -> tuple[list[int], int, list[int]]:
        """(reference rows, label row = first positive, masked rows = references + other positives)."""
        pos = self.bank.pos
        refs = [pos[r] for r in q.ref_ids if r in pos]
        g = [pos[x] for x in self.gt.get(q.qid, []) if x in pos]
        label = g[0] if g else -1
        mask = sorted({*refs, *g[1:]} - {label})
        return refs, label, mask


class GalleryCollate:
    """Image sources -> processor inputs of the gallery prompt (eval_retriever.encode_images); runs in workers."""

    def __init__(self, enc):
        self.enc = enc

    def __call__(self, sources):
        ims = [open_rgb(s) for s in sources]
        return self.enc.batch_inputs([None] * len(ims), [[im] for im in ims], er.QWEN3_DEFAULT_INSTRUCTION)


class QueryCollate:
    """[(set index, query row)] -> (processor inputs of the query prompt, labels, mask rows, mask cols, set index)."""

    def __init__(self, enc, sets: list[QSet]):
        self.enc, self.sets = enc, sets

    def __call__(self, items):
        import torch
        s = items[0][0]
        qs = self.sets[s]
        texts, lists, labels, mr, mc = [], [], [], [], []
        for k, (_s, i) in enumerate(items):
            q = qs.queries[i]
            refs, label, mask = qs.rows(q)
            texts.append(q.text)
            lists.append([open_rgb(qs.bank.sources[r]) for r in refs])
            labels.append(label)
            mr += [k] * len(mask)
            mc += mask
        inputs = self.enc.batch_inputs(texts, lists, self.enc.instruction)
        return (inputs, torch.tensor(labels, dtype=torch.long), torch.tensor(mr, dtype=torch.long),
                torch.tensor(mc, dtype=torch.long), s)


class _Items:
    """items[i] for a plain batch_size loader; items=None: the sampler's keys themselves ((set, row) pairs)."""

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items) if self.items is not None else 0

    def __getitem__(self, i):
        return self.items[i] if self.items is not None else i


def loader(items, collate, batch: int, workers: int, sampler=None):
    from torch.utils.data import DataLoader
    kw = dict(batch_sampler=sampler) if sampler is not None else dict(batch_size=batch, shuffle=False)
    return DataLoader(_Items(items), collate_fn=collate, num_workers=workers,
                      persistent_workers=False, prefetch_factor=4 if workers else None, **kw)


# ----------------------------------------------------------------------------- encoding

def encode_bank(enc, penc, sources: list, batch: int, workers: int, desc: str) -> np.ndarray:
    """Base-model gallery embeddings (adapter disabled if one is attached) [N, D] float32."""
    import torch
    from tqdm import tqdm
    out = []
    with torch.inference_mode(), enc.gallery_mode():
        for inp in tqdm(loader(sources, GalleryCollate(penc), batch, workers), desc=desc, unit="batch",
                        mininterval=10):
            out.append(enc.forward(inp).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def bank_cached(enc_fn, qs: QSet, cache_name: str, isettings: dict, batch: int, workers: int) -> np.ndarray:
    """Load (or encode once and save) the frozen base-model bank of a set, in eval_retriever's index format."""
    cdir = CACHE / tag(BASE_ID)
    path, stats = cdir / f"index_{cache_name}.npz", cdir / f"index_{cache_name}.stats.json"
    if er.cached_index_ok(path, stats, qs.bank.ids, isettings):
        log(f"{qs.name}: target bank from cache {path}")
        return er.load_gallery(path, qs.bank.ids)
    enc, penc = enc_fn()
    t = time.time()
    emb = encode_bank(enc, penc, qs.bank.sources, batch, workers, f"bank {qs.name}")
    dt = time.time() - t
    cdir.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        np.savez(f, ids=np.array(qs.bank.ids, dtype=str), emb=emb.astype(np.float16))
    write_json(stats, {"model_id": BASE_ID, "settings": isettings, "n": len(qs.bank.ids), "seconds": round(dt, 2),
                       "ms_per_image": round(1000 * dt / max(len(qs.bank.ids), 1), 2), "gpu": gpu_name(),
                       "set": qs.name, "writer": "finetune_qwen3emb"})
    log(f"{qs.name}: encoded {len(qs.bank.ids)} bank images in {dt:.0f}s -> {path}")
    return er.load_gallery(path, qs.bank.ids)  # float16 round trip, exactly what later runs load


def encode_query_list(enc, penc, queries: list[Query], bank: Bank, batch: int, workers: int) -> np.ndarray:
    """Query embeddings with the current adapter, eval mode (as eval_retriever.encode_queries, multi_image)."""
    import torch
    qs = QSet("eval", queries, {}, bank)
    coll = QueryCollate(penc, [qs])
    out = []
    enc.model.eval()
    with torch.inference_mode():
        for inp, *_ in loader([(0, i) for i in range(len(queries))], coll, batch, workers):
            out.append(enc.forward(inp).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


@dataclass
class EvalSet:
    name: str
    queries: list[Query]
    gt: dict[str, list[str]]
    bank: Bank            # reference images
    G: np.ndarray         # gallery embeddings [N, D]
    gallery_ids: list[str]
    subsets: dict | None = None


def run_eval(enc, penc, es: EvalSet, batch: int, workers: int) -> dict:
    Q = encode_query_list(enc, penc, es.queries, es.bank, batch, workers)
    ranked = er.rank_with_subsets(Q, es.G, es.queries, es.gallery_ids, es.subsets, k=50)
    gt = {q.qid: es.gt[q.qid] for q in es.queries}
    sub = {q: es.subsets[q] for q in gt if es.subsets and q in es.subsets} or None
    m = evaluate(ranked, gt, sub)
    m["score"] = selection_score(m)
    return {k: round(float(v), 3) for k, v in m.items()}


# ----------------------------------------------------------------------------- main

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-images-root", default=None, help="CIRR train images: <root>/<images.csv location>")
    ap.add_argument("--train-sets", nargs="+", default=["cirr"], help="cirr and/or data/extra/<name> sets")
    ap.add_argument("--images-root", nargs="+", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--set-dir", nargs="+", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--set-weights", nargs="+", default=None,
                    help="sampling probability per set: name=w ... (default: proportional to size)")
    ap.add_argument("--train-source", default="train", choices=["train", "val"],
                    help="val = SMOKE TEST ONLY: train on CIRR val queries/images (leaks val)")
    ap.add_argument("--epochs", type=float, default=2, help="may be fractional (e.g. 0.5)")
    ap.add_argument("--steps-per-epoch", type=int, default=None, help="optimiser steps (default: one pass)")
    ap.add_argument("--batch", type=int, default=32, help="queries per optimiser step")
    ap.add_argument("--micro-batch", type=int, default=None,
                    help="queries per forward (default = --batch; accumulation = batch / micro-batch)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of all steps (or >= 1: steps)")
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.03, help="InfoNCE temperature (fixed unless --learn-temp)")
    ap.add_argument("--learn-temp", action="store_true", help="learnable 1/tau (init 1/--tau, clamp <= 100)")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-vision", action="store_true", help="also LoRA on the vision blocks (query side only)")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--no-check-files", action="store_true")
    ap.add_argument("--bank-batch", type=int, default=16, help="images per forward when encoding target banks")
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=0, help="also evaluate every N optimiser steps (0 = epochs)")
    ap.add_argument("--save-every", type=int, default=100, help="save resumable checkpoint every N steps (0 = off)")
    ap.add_argument("--resume", action="store_true", help="resume from <out>/checkpoint.pt if present")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--select", default="R@1", choices=["R@1", "score"], help="train-dev selection metric")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-frac", type=float, default=0.05)
    ap.add_argument("--dev-seed", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=None, help="smoke: first N training queries per set")
    ap.add_argument("--limit-dev", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None, help="first N val queries (gallery is full)")
    ap.add_argument("--no-val", action="store_true")
    ap.add_argument("--no-eval0", action="store_true")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke: stop after N optimiser steps")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="adapter dir (default: eval_retriever's path for the -ft model)")
    ap.add_argument("--no-caches", action="store_true", help="skip writing the eval_retriever caches")
    ap.add_argument("--cache-batch", type=int, default=8)
    ap.add_argument("--cache-limit", type=int, default=None)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    import torch
    a.micro_batch = a.micro_batch or a.batch
    if a.batch % a.micro_batch:
        raise SystemExit(f"--batch {a.batch} must be a multiple of --micro-batch {a.micro_batch}")
    accum = a.batch // a.micro_batch
    out = Path(a.out) if a.out else Path(er.MODELS[FT_NAME][0])
    if not a.no_caches and out.resolve() != Path(er.MODELS[FT_NAME][0]).resolve():
        raise SystemExit(f"--out {out} is not where eval_retriever looks ({er.MODELS[FT_NAME][0]}): add --no-caches")
    if a.train_source == "val" and not a.no_caches:
        raise SystemExit("--train-source val is a smoke test (trains on val): it needs --no-caches and --out")
    device = er._resolve_device(a.device)
    cuda = device.startswith("cuda")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    images_roots = parse_kv([x for g in a.images_root for x in g], "--images-root")
    if a.train_images_root:
        images_roots.setdefault("cirr", a.train_images_root)
    set_dirs = parse_kv([x for g in a.set_dir for x in g], "--set-dir")
    if len(set(a.train_sets)) != len(a.train_sets):
        raise SystemExit("--train-sets: duplicate names")

    # processor-only encoder (pickled into DataLoader workers); the model is loaded below
    penc = er.Qwen3VLEmbEncoder(BASE_ID, device, load_model=False, attn_implementation=a.attn)
    ns = SimpleNamespace(dtype=None, instruction=None, min_image_tokens=None, max_image_tokens=None,
                         multi_ref=None)
    qsettings = er.settings_for(BASE_NAME, device, ns)
    if penc.settings != qsettings:
        raise SystemExit(f"encoder settings {penc.settings} != eval_retriever's {qsettings}")
    isettings = er.index_settings(qsettings)

    model_box = {}

    def get_model():
        if "enc" not in model_box:
            t = time.time()
            model_box["enc"] = er.Qwen3VLEmbEncoder(BASE_ID, device, attn_implementation=a.attn)
            log(f"{BASE_ID} loaded on {device} in {time.time() - t:.0f}s ({gpu_name()})")
        return model_box["enc"], penc

    # --- CIRR (train + train-dev) and val ------------------------------------------------------------------
    t_data = time.time()
    val_gt, val_subsets = load_cirr_official(DATA / "cirr_official" / "cap.rc2.val.json")
    vbank = None
    if a.train_source == "val":
        vbank = val_bank()
        cq, cgt, cbank, cmiss, ccache = (load_queries(CODABENCH / "public-inputs" / "queries.csv"), val_gt,
                                         vbank, 0, "public")
    else:
        if "cirr" not in images_roots:
            raise SystemExit("--train-images-root (or --images-root cirr=DIR) is required")
        d = set_dir("cirr", set_dirs)
        cbank, cmiss = folder_bank(d / "images.csv", Path(images_roots["cirr"]), not a.no_check_files)
        cq, cgt, ccache = load_queries(d / "queries.csv"), load_gt(d / "gt.csv"), "train-cirr"
    if cmiss:
        log(f"WARNING: {cmiss} CIRR train images missing under {images_roots.get('cirr')}")
    ckeep, cdrop = usable(cq, cgt, cbank)
    if not ckeep:
        raise SystemExit(f"no usable CIRR queries ({cdrop})")
    from train_combiner import split_by_reference  # same train-dev split as the Combiner / finetune_bgevl
    tr_idx, dev_idx = split_by_reference(ckeep, a.dev_frac, a.dev_seed)
    tr_idx = tr_idx[: a.limit_train] if a.limit_train else tr_idx
    dev_idx = dev_idx[: a.limit_dev] if a.limit_dev else dev_idx
    cirr = QSet("cirr", [ckeep[i] for i in tr_idx], cgt, cbank)
    cirr.emb = bank_cached(get_model, cirr, ccache, isettings, a.bank_batch, a.workers)
    dev_q = [ckeep[i] for i in dev_idx]

    sets, drops = [], {"cirr": {**cdrop, "missing_files": cmiss}}
    for s in a.train_sets:
        if s == "cirr":
            sets.append(cirr)
            continue
        d = set_dir(s, set_dirs)
        if s not in images_roots:
            raise SystemExit(f"train set {s}: give --images-root {s}=DIR")
        bank, miss = folder_bank(d / "images.csv", Path(images_roots[s]), not a.no_check_files)
        sgt = load_gt(d / "gt.csv")
        keep, drop = usable(load_queries(d / "queries.csv"), sgt, bank)
        keep = keep[: a.limit_train] if a.limit_train else keep
        drops[s] = {**drop, "missing_files": miss}
        if not keep:
            raise SystemExit(f"train set {s}: no usable queries ({drops[s]})")
        qs = QSet(s, keep, sgt, bank)
        qs.emb = bank_cached(get_model, qs, f"train-{s}", isettings, a.bank_batch, a.workers)
        sets.append(qs)

    evals: dict[str, EvalSet] = {}
    if dev_q:
        evals["dev"] = EvalSet("dev", dev_q, {q.qid: cgt[q.qid] for q in dev_q}, cbank, cirr.emb, cbank.ids)
    if not a.no_val:
        vbank = vbank or val_bank()
        vq = [q for q in load_queries(CODABENCH / "public-inputs" / "queries.csv") if q.qid in val_gt]
        vq = vq[: a.limit_val] if a.limit_val else vq
        vset = QSet("val", vq, val_gt, vbank)
        vG = bank_cached(get_model, vset, "public", isettings, a.bank_batch, a.workers)
        evals["val"] = EvalSet("val", vq, {q.qid: val_gt[q.qid] for q in vq}, vbank, vG, vbank.ids, val_subsets)
    select_on = "dev" if "dev" in evals else ("val" if "val" in evals else None)
    if select_on != "dev":
        log(f"WARNING: no train-dev split: selecting on {select_on or 'the last step'}")

    sizes = [len(qs.queries) for qs in sets]
    probs = set_probs([qs.name for qs in sets], sizes, a.set_weights)
    steps_ep = a.steps_per_epoch or max(1, math.ceil(sum(sizes) / a.batch))
    total = max(1, int(round(a.epochs * steps_ep)))
    if a.max_steps:
        total = min(total, a.max_steps)
    log(f"data ready in {time.time() - t_data:.0f}s: train sets "
        + ", ".join(f"{qs.name}={n} (p={p:.3f}, bank {len(qs.bank.ids)})" for qs, n, p in zip(sets, sizes, probs))
        + f"; train-dev {len(dev_q)}; val {len(evals['val'].queries) if 'val' in evals else 0}; dropped {drops}; "
        f"{steps_ep} steps/epoch, {total} steps, batch {a.batch} = {accum} x {a.micro_batch}")

    # --- model + LoRA -------------------------------------------------------------------------------------
    enc, _ = get_model()
    pm, params = apply_lora(enc.model, a.lora_r, a.lora_alpha, a.lora_dropout, a.lora_vision)
    enc.peft = pm  # gallery_mode() now disables the adapter
    if not a.no_grad_ckpt:
        enc.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    dev_t = torch.device(device)
    log_scale = torch.nn.Parameter(torch.tensor(math.log(1.0 / a.tau), device=dev_t), requires_grad=a.learn_temp)
    max_log_scale = math.log(100.0)
    lora_params = [p for p in pm.parameters() if p.requires_grad]
    groups = [{"params": lora_params, "weight_decay": a.wd}]
    if a.learn_temp:
        groups.append({"params": [log_scale], "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.999), eps=1e-8)
    warm = int(a.warmup) if a.warmup >= 1 else int(round(a.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm
        else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    banks = [torch.as_tensor(qs.emb, dtype=torch.float32, device=dev_t) for qs in sets]
    log(f"LoRA r={a.lora_r} alpha={a.lora_alpha} dropout={a.lora_dropout} on {params['lora_modules']} modules "
        f"({'LLM + vision' if a.lora_vision else 'LLM only'}): {params['lora']:,} trainable params "
        f"({params['lora_vision']:,} vision); base {params['base']:,}; tau "
        f"{'learnable, init ' if a.learn_temp else ''}{a.tau}; warmup {warm}/{total} steps")

    sampler = MixedBatches(sizes, a.micro_batch, probs, total * accum, a.seed)  # one set per micro-batch

    # --- train --------------------------------------------------------------------------------------------
    config = dict(vars(a))
    config.update(model_id=BASE_ID, ft_name=FT_NAME, steps_per_epoch=steps_ep, total_steps=total,
                  warmup_steps=warm, accum=accum, target_regex=lora_target_regex(a.lora_vision),
                  set_probs={qs.name: round(float(p), 4) for qs, p in zip(sets, probs)})
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "checkpoint.pt"
    hist, best, best_step, best_m = [], -1.0, None, None
    step, run_loss, run_n, t_train = 0, 0.0, 0, 0.0

    def save_checkpoint(cur_step: int):
        tmp = ckpt_path.with_suffix(".pt.tmp")
        lora_state = {k: v.detach().cpu() for k, v in pm.state_dict().items() if "lora_" in k}
        state = {
            "step": cur_step,
            "lora_state": lora_state,
            "log_scale": log_scale.detach().cpu(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if cuda else None,
            },
            "best": best, "best_step": best_step, "best_m": best_m,
            "hist": hist, "t_train": t_train, "run_loss": run_loss, "run_n": run_n,
        }
        torch.save(state, tmp)
        os.replace(tmp, ckpt_path)
        log(f"  checkpoint saved (step {cur_step}/{total}) -> {ckpt_path}")

    resumed = False
    if a.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        missing, unexpected = pm.load_state_dict(ck["lora_state"], strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected keys in checkpoint lora_state: {unexpected[:5]}")
        with torch.no_grad():
            log_scale.copy_(ck["log_scale"].to(dev_t))
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        random.setstate(ck["rng"]["python"])
        np.random.set_state(ck["rng"]["numpy"])
        torch.set_rng_state(ck["rng"]["torch"])
        if cuda and ck["rng"].get("cuda") is not None:
            try:
                torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
            except Exception as e:
                log(f"WARNING: could not restore CUDA RNG state ({e}); continuing")
        step = int(ck["step"])
        best, best_step, best_m = ck["best"], ck["best_step"], ck["best_m"]
        hist = list(ck["hist"])
        t_train = float(ck["t_train"])
        run_loss, run_n = float(ck.get("run_loss", 0.0)), int(ck.get("run_n", 0))
        resumed = True
        log(f"resumed from {ckpt_path} at step {step}/{total} (best_step={best_step}, best={best:.3f}, "
            f"t_train={t_train:.0f}s)")

    if resumed and step > 0:
        # Advance deterministic sampler to the exact micro-batch after `step` (immune to DataLoader prefetching)
        sampler.steps = min(step, total) * accum
        for _ in sampler:
            pass
    remaining = max(0, total - step)
    sampler.steps = remaining * accum
    train_dl = loader(None, QueryCollate(penc, sets), a.micro_batch, a.workers, sampler=sampler) if remaining else []
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    def meta(final: bool) -> dict:
        return {"model_id": BASE_ID, "ft_name": FT_NAME, "config": config, "params": params,
                "train_sets": dict(zip([qs.name for qs in sets], sizes)), "n_train_dev": len(dev_q),
                "n_val": len(evals["val"].queries) if "val" in evals else 0, "dropped": drops,
                "select_on": select_on, "select_metric": a.select, "best_step": best_step, "best": best_m,
                "train_seconds": round(t_train, 1),
                "peak_gpu_mem_gib": round(torch.cuda.max_memory_allocated() / GIB, 3) if cuda else None,
                "gpu": gpu_name(), "final": final, "history": hist,
                "smoke_trained_on_val": a.train_source == "val"}

    def evaluate_all(cur_step: int, loss: float | None):
        nonlocal best, best_step, best_m
        t = time.time()
        m = {k: run_eval(enc, penc, es, a.eval_batch, a.workers) for k, es in evals.items()}
        ev_s = time.time() - t
        hist.append({"step": cur_step, "epoch": round(cur_step / steps_ep, 3), "loss": loss,
                     "scale": round(float(log_scale.exp()), 3), "lr": sched.get_last_lr()[0],
                     "train_seconds": round(t_train, 1), "eval_seconds": round(ev_s, 1), **m})
        parts = [f"step {cur_step} (ep {cur_step / steps_ep:.2f})", f"loss {loss:.4f}" if loss is not None else "loss -"]
        for k, cols in (("dev", DEV_COLS), ("val", VAL_COLS)):
            if k in m:
                parts.append(k + " " + " ".join(f"{c}={m[k].get(c, float('nan')):.2f}" for c in cols))
        log(" | ".join(parts) + f" | eval {ev_s:.0f}s")
        sc = m[select_on][a.select] if select_on else float(cur_step)
        if sc > best:
            best, best_step, best_m = sc, cur_step, m
            pm.save_pretrained(out)
            write_json(out / "finetune.json", meta(False))
            log(f"  new best ({select_on} {a.select} {sc:.2f}): adapter saved -> {out}")
        enc.model.train()

    if not resumed and not a.no_eval0 and evals:
        evaluate_all(0, None)
    enc.model.train()
    micro, win_loss, win_n = 0, 0.0, 0
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    for inputs, labels, mr, mc, s in train_dl:
        q = enc.forward(inputs)
        loss_vec = bank_info_nce(q, banks[s], labels.to(dev_t), mr.to(dev_t), mc.to(dev_t), log_scale.exp())
        (loss_vec.sum() / a.batch).backward()
        li = float(loss_vec.detach().sum())
        run_loss, run_n, win_loss, win_n = run_loss + li, run_n + len(labels), win_loss + li, win_n + len(labels)
        micro += 1
        if micro % accum:
            continue
        if a.clip_grad:
            torch.nn.utils.clip_grad_norm_(lora_params, a.clip_grad)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if a.learn_temp:
            with torch.no_grad():
                log_scale.clamp_(max=max_log_scale)
        step += 1
        if step % a.log_every == 0 or step == total:
            if cuda:
                torch.cuda.synchronize()
            el = t_train + time.time() - t0
            sps = el / step
            log(f"step {step}/{total} loss {win_loss / max(win_n, 1):.4f} | {sps:.2f} s/step "
                f"({1000 * sps / a.batch:.0f} ms/query) | epoch ~{sps * steps_ep / 60:.1f} min, "
                f"left ~{sps * (total - step) / 60:.1f} min | lr {sched.get_last_lr()[0]:.2e} | "
                f"peak {torch.cuda.max_memory_allocated() / GIB if cuda else 0:.2f} GiB")
            win_loss, win_n = 0.0, 0
        at_epoch = step % steps_ep == 0
        need_eval = evals and (step == total or at_epoch or (a.eval_every and step % a.eval_every == 0))
        need_ckpt = a.save_every and (step % a.save_every == 0 or step == total)
        if need_eval or need_ckpt:
            if cuda:
                torch.cuda.synchronize()
            t_train += time.time() - t0
            if need_eval:
                evaluate_all(step, run_loss / max(run_n, 1))
                run_loss, run_n = 0.0, 0
            if need_ckpt:
                save_checkpoint(step)
            t0 = time.time()
        if step >= total:
            break
    if not evals:  # nothing to select on: keep the last adapter
        t_train += time.time() - t0
        best_step = step
        pm.save_pretrained(out)

    info = meta(True)
    write_json(out / "finetune.json", info)
    v = (best_m or {}).get("val")
    log(f"best step {best_step} (select on {select_on} {a.select}); train {t_train:.0f}s, "
        f"peak GPU {info['peak_gpu_mem_gib']} GiB; LoRA {params['lora']:,} params -> {out}")

    # --- caches for fuse_extra via eval_retriever (gallery = the base model's cache) -----------------------
    final, src = v, "training-loop eval of the best step"
    if not a.no_caches:
        del train_dl, opt, banks
        model_box.clear()
        del enc, pm
        if cuda:
            torch.cuda.empty_cache()
        args = ["--model", FT_NAME, "--batch", str(a.cache_batch), "--device", device]
        if a.cache_limit:
            args += ["--limit", str(a.cache_limit)]
        log(f"writing caches: eval_retriever {' '.join(args)}")
        final, src = er.main(args), f"eval_retriever caches (cache/{er.cache_tag(FT_NAME)})"
        info["cache_metrics"] = final
        write_json(out / "finetune.json", info)
    if final:
        print(f"FT {FT_NAME} val R@1={final['R@1']:.2f} R@5={final['R@5']:.2f} R@10={final['R@10']:.2f} "
              f"R@50={final['R@50']:.2f} mAP@10={final['mAP@10']:.2f} Rsub@1={final.get('Rsub@1', float('nan')):.2f}"
              f" (best step {best_step}; LoRA {params['lora']:,} params; {src})", flush=True)
    return info


if __name__ == "__main__":
    main()
