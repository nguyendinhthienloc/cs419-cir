r"""Fine-tune BGE-VL (a CLIP checkpoint) end to end for composed image retrieval, then cache it for fuse_extra.

    python scripts/finetune_bgevl.py --model BAAI/BGE-VL-base --train-images-root /content/cirr_train
        [--train-sets cirr fiq lasco] [--images-root fiq=/content/fiq ...] [--set-weights cirr=1 fiq=0.5 ...]
        [--epochs 4] [--batch 256] [--lr-text 1e-5] [--lr-vision 5e-6] [--wd 0.05] [--warmup 0.05]
        [--vision-train-blocks 4] [--grad-ckpt] [--workers 8] [--pixel-cache /content/pixcache]
        [--seed 0] [--dev-frac 0.05] [--dev-seed 0] [--no-caches]

Model: the checkpoint loads as a plain transformers CLIPModel (see eval_retriever.BGEVLEncoder), and training uses
the SAME composition as inference:
    query  = normalize(text_features(instruction) + image_features(reference))
    target = normalize(image_features(target))
Loss: symmetric InfoNCE over in-batch targets (query->target and target->query), scaled by the model's own
learnable logit_scale (clamped <= ln 100; --logit-scale-init resets it). In-batch columns that hold the same
target image, or the query's own reference image, are masked (they are not negatives).
Trainable: the whole text tower + text_projection + logit_scale; for the vision tower only the last
--vision-train-blocks transformer blocks + post_layernorm + visual_projection (N >= number of blocks: the whole
tower; N = -1: vision fully frozen, so gallery features stay exactly pretrained). AdamW (no weight decay on
1-D params / logit_scale), linear warmup + cosine decay, bf16 autocast, optional gradient checkpointing.

Data (CIRR = Codabench train-data CSVs; images under --train-images-root/<images.csv location>):
  Images are preprocessed by the model's CLIPProcessor (resize + centre crop, no normalisation) and kept as
  uint8; normalisation happens on the GPU, so pixels match eval_retriever's processor path exactly. CIRR images
  are decoded ONCE with a DataLoader (--workers) into RAM (16,939 train images ~ 2.5 GB at 224 px;
  --pixel-cache DIR saves/reuses them as .npy). Extra sets (--train-sets, data/extra/<name>/{queries,gt,images}.csv
  in the same format, images under --images-root <name>=DIR) are decoded on the fly by DataLoader workers.
  Each batch comes from ONE dataset; the dataset of each step is drawn with probability --set-weights
  (default: proportional to its number of training queries). Steps per epoch = sum over sets of
  ceil(n_set / batch) (one pass in expectation) unless --steps-per-epoch is given. CIRR alone = one shuffled pass.

Model selection: 5% of CIRR train queries held out by reference image (train_combiner.split_by_reference,
--dev-frac 0.05, --dev-seed 0, so the same split as the Combiner). After every epoch (and before training,
epoch 0 = zero-shot): train-dev R@1/5/10/50 against the full CIRR train gallery, and CIRR val R@1/5/10/50, mAP@10,
Rsub@1 against the 2,297 val images (reference masked; gt + subsets from cap.rc2.val.json). The epoch with the
best train-dev score = mean(R@1, R@5, R@10) is kept; val is only reported.

Outputs:
  $CIR_ROOT/cache/finetuned/bge-vl-{base,large}-cirr/   save_pretrained model + processor (best epoch, written on
                                                        every improvement) + finetune.json (config, history,
                                                        params, train seconds, peak GPU memory, best metrics)
  then eval_retriever --model bge-vl-{base,large}-ft writes the caches fuse_extra reads:
  $CIR_ROOT/cache/bge-vl-{base,large}-ft/index_public.npz, cq_emb_public.npy (+ .meta.json, stats)
  so `python scripts/fuse_extra.py --extra bge-vl-base-ft ...` works.

Smoke test without CIRR train images (local): --train-source val trains on (a few) val queries with the val images
from parquet; this leaks val, so use it only to check that the code runs (and --out / --no-caches).
"""
from __future__ import annotations

import argparse
import io
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

if os.name == "nt":  # local dev box: keep model weights off the (full) system drive
    os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent.parent / "cache" / "hf"))

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_pipeline import (CODABENCH, DATA, HF_SPLITS, REPO, gpu_name, read_json,  # noqa: E402
                          write_json)
from cir.data import IMG_PREFIX, Query, load_cirr_official, load_gt, load_image_index, load_queries  # noqa: E402
from cir.metrics import evaluate, selection_score  # noqa: E402

GIB = 1024 ** 3
BASES = {  # name -> (hub id, fine-tuned eval_retriever name, default batch, default cache batch)
    "bge-vl-base": ("BAAI/BGE-VL-base", "bge-vl-base-ft", 256, 64),
    "bge-vl-large": ("BAAI/BGE-VL-large", "bge-vl-large-ft", 128, 64),
}
DEV_COLS = ["R@1", "R@5", "R@10", "R@50", "score"]
VAL_COLS = ["R@1", "R@5", "R@10", "R@50", "mAP@10", "Rsub@1", "score"]


def log(msg: str):
    print(f"[finetune_bgevl] {msg}", flush=True)


def resolve_model(name: str) -> str:
    for k, (hub, *_rest) in BASES.items():
        if name in (k, hub):
            return k
    raise SystemExit(f"--model {name}: choose from {[v[0] for v in BASES.values()]}")


# ----------------------------------------------------------------------------- model maths (unit-tested)

def compose(text_feat, img_feat):
    """Composed query exactly as eval_retriever.BGEVLEncoder.encode_queries: normalize(text + image)."""
    import torch.nn.functional as F
    return F.normalize(text_feat.float() + img_feat.float(), dim=-1)


def contrastive_loss(q, t, scale, tgt_ids, ref_ids):
    """Symmetric InfoNCE between composed queries q [B, D] and targets t [B, D] (both unit norm).
    Off-diagonal cells whose target image equals row i's target (a duplicate positive) or row i's
    reference image (never retrievable) are masked out of both directions."""
    import torch
    import torch.nn.functional as F
    logits = scale * (q.float() @ t.float().T)
    B = logits.shape[0]
    eye = torch.eye(B, dtype=torch.bool, device=logits.device)
    mask = ((tgt_ids[:, None] == tgt_ids[None, :]) | (ref_ids[:, None] == tgt_ids[None, :])) & ~eye
    logits = logits.masked_fill(mask, float("-inf"))
    y = torch.arange(B, device=logits.device)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


def set_trainable(model, vision_blocks: int) -> dict:
    """Freeze everything, then unfreeze text tower + text_projection + logit_scale and the last `vision_blocks`
    vision blocks + post_layernorm + visual_projection (vision_blocks < 0: no vision parameter;
    >= number of blocks: the whole vision tower). Returns parameter counts."""
    for p in model.parameters():
        p.requires_grad_(False)
    train = [model.text_model, model.text_projection]
    layers = model.vision_model.encoder.layers
    if vision_blocks >= 0:
        n = min(vision_blocks, len(layers))
        train += list(layers[len(layers) - n:]) + [model.vision_model.post_layernorm, model.visual_projection]
        if vision_blocks >= len(layers):
            train += [model.vision_model.embeddings, model.vision_model.pre_layrnorm]
    for m in train:
        for p in m.parameters():
            p.requires_grad_(True)
    model.logit_scale.requires_grad_(True)
    vis = sum(p.numel() for n_, p in model.named_parameters()
              if p.requires_grad and (n_.startswith("vision_model") or n_.startswith("visual_projection")))
    return {"total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "trainable_vision": vis}


def _feat(out):
    """get_*_features returns a tensor in transformers 4.x and an output object in 5.x (eval_retriever._feat)."""
    import torch
    if isinstance(out, torch.Tensor):
        return out
    pooled = getattr(out, "pooler_output", None)
    return pooled if pooled is not None else out[0]


# ----------------------------------------------------------------------------- images

class _Decode:
    """Dataset over image sources (a path, or encoded bytes) -> uint8 [3, H, W] after the CLIP processor's
    resize + centre crop (no normalisation; the processor output is k/255, so the uint8 round trip is exact)."""

    def __init__(self, sources: list, image_processor):
        self.sources, self.ip = sources, image_processor

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, i):
        return to_uint8(self.ip, self.sources[i])


def to_uint8(ip, src):
    import torch
    from PIL import Image
    with Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src) as im:
        im = im.convert("RGB")
    px = ip(images=[im], return_tensors="pt", do_normalize=False)["pixel_values"][0]
    return (px * 255).round().clamp_(0, 255).to(torch.uint8)


def decode_all(sources: list, ip, workers: int, desc: str):
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    first = to_uint8(ip, sources[0])
    out = torch.empty((len(sources), *first.shape), dtype=torch.uint8)
    dl = DataLoader(_Decode(sources, ip), batch_size=32, num_workers=workers, collate_fn=torch.stack)
    i = 0
    for b in tqdm(dl, desc=desc, unit="batch", mininterval=10):
        out[i:i + len(b)] = b
        i += len(b)
    return out


@dataclass
class Bank:
    """Image ids + optional pre-decoded uint8 pixels (else `sources` are decoded on the fly)."""
    ids: list[str]
    sources: list
    pix: object = None  # torch uint8 [N, 3, H, W] or None
    pos: dict = field(default_factory=dict)

    def __post_init__(self):
        self.pos = {i: n for n, i in enumerate(self.ids)}


def predecode(bank: Bank, ip, workers: int, name: str, cache_dir: str | None):
    import torch
    import hashlib
    import json
    size = getattr(ip.crop_size, "height", None) or 224
    # resize/crop settings only (mean/std are applied later on the GPU)
    pre = {k: str(v) for k, v in sorted(ip.to_dict().items())
           if k in ("size", "crop_size", "resample", "do_resize", "do_center_crop", "do_convert_rgb")}
    key = hashlib.sha1(json.dumps(pre, sort_keys=True).encode()).hexdigest()[:10]
    f = Path(cache_dir) / f"pix_{name}_{size}_{key}.npy" if cache_dir else None
    if f is not None and f.exists() and (read_json(f.with_suffix(".json"), {}) or {}).get("ids") == bank.ids:
        bank.pix = torch.from_numpy(np.load(f))
        log(f"{name}: {len(bank.ids)} images from pixel cache {f}")
        return
    t = time.time()
    bank.pix = decode_all(bank.sources, ip, workers, f"decode {name}")
    log(f"{name}: decoded {len(bank.ids)} images in {time.time() - t:.0f}s "
        f"({bank.pix.numel() / GIB:.2f} GiB uint8)")
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, bank.pix.numpy())
        write_json(f.with_suffix(".json"), {"ids": bank.ids, "preprocess": pre}, indent=None)


def parquet_bytes(files, wanted: list[str], id_col="id", img_col="img") -> dict[str, bytes]:
    import pyarrow.parquet as pq
    want, out = set(wanted), {}
    for f in files:
        for b in pq.ParquetFile(f).iter_batches(batch_size=256, columns=[id_col, img_col]):
            for rid, img in zip(b.column(id_col).to_pylist(), b.column(img_col).to_pylist()):
                key = rid if rid.startswith(IMG_PREFIX) else IMG_PREFIX + rid
                if key in want:
                    out[key] = img["bytes"] if isinstance(img, dict) else img
    missing = [i for i in wanted if i not in out]
    if missing:
        raise SystemExit(f"{len(missing)} images missing from parquet, e.g. {missing[:3]}")
    return out


def val_bank() -> Bank:
    images_csv = CODABENCH / "public-inputs" / "images.csv"
    ids = [i for i, _ in load_image_index(images_csv)]
    shards = sorted((DATA / "hf" / "cirr_imgs" / "data").glob(f"{HF_SPLITS['public']}-*.parquet"))
    if not shards:
        raise SystemExit(f"no val parquet under {DATA / 'hf' / 'cirr_imgs' / 'data'} (scripts/fetch_data.py)")
    blobs = parquet_bytes(shards, ids)
    return Bank(ids, [blobs[i] for i in ids])


def folder_bank(images_csv: Path, root: Path, check: bool) -> tuple[Bank, int]:
    ids, src, miss = [], [], 0
    for i, loc in load_image_index(images_csv):
        p = root / loc.lstrip("/")
        if check and not p.exists():
            miss += 1
            continue
        ids.append(i)
        src.append(str(p))
    return Bank(ids, src), miss


# ----------------------------------------------------------------------------- training sets

@dataclass
class TrainSet:
    name: str
    queries: list[Query]
    gt: dict[str, list[str]]
    bank: Bank
    ref: np.ndarray = None   # [Q] bank row of the first reference
    tgt: np.ndarray = None   # [Q] bank row of the first positive

    def __post_init__(self):
        self.ref = np.array([self.bank.pos[q.ref_ids[0]] for q in self.queries], np.int64)
        self.tgt = np.array([self.bank.pos[self.gt[q.qid][0]] for q in self.queries], np.int64)

    def subset(self, idx) -> "TrainSet":
        qs = [self.queries[i] for i in idx]
        return TrainSet(self.name, qs, {q.qid: self.gt[q.qid] for q in qs}, self.bank)


def usable(queries: list[Query], gt: dict, bank: Bank) -> tuple[list[Query], dict]:
    """Queries with a positive and all images available (train_combiner.build_train_set's rule)."""
    keep, drop = [], {"no_gt": 0, "missing_image": 0}
    for q in queries:
        g = gt.get(q.qid)
        if not g:
            drop["no_gt"] += 1
        elif not q.ref_ids or any(r not in bank.pos for r in q.ref_ids) or g[0] not in bank.pos:
            drop["missing_image"] += 1
        else:
            keep.append(q)
    return keep, drop


def set_dir(name: str, overrides: dict) -> Path:
    if name in overrides:
        return Path(overrides[name])
    if name == "cirr":
        return CODABENCH / "train-data"
    for d in (REPO / "data" / "extra" / name, DATA / "extra" / name):
        if (d / "queries.csv").exists():
            return d
    raise SystemExit(f"train set {name}: no data/extra/{name}/queries.csv under {REPO} or {DATA} (use --set-dir)")


def parse_kv(items: list[str], what: str) -> dict[str, str]:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"{what}: expected name=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def set_probs(names: list[str], sizes: list[int], spec: list[str] | None) -> np.ndarray:
    """--set-weights: 'name=w ...' or one number per --train-sets entry; default proportional to size."""
    if not spec:
        w = np.asarray(sizes, np.float64)
    elif all("=" in s for s in spec):
        kv = {k: float(v) for k, v in parse_kv(spec, "--set-weights").items()}
        unknown = set(kv) - set(names)
        if unknown:
            raise SystemExit(f"--set-weights: unknown sets {sorted(unknown)}")
        w = np.array([kv.get(n, 0.0) for n in names], np.float64)
    else:
        if len(spec) != len(names):
            raise SystemExit(f"--set-weights: {len(spec)} values for {len(names)} train sets")
        w = np.array([float(x) for x in spec], np.float64)
    w = np.where(np.asarray(sizes) > 0, w, 0.0)
    if (w < 0).any() or w.sum() <= 0:
        raise SystemExit(f"--set-weights: need non-negative weights with a positive sum (got {w.tolist()})")
    return w / w.sum()


class MixedBatches:
    """Batch sampler: each step draws ONE dataset with probability `probs`, then the next `batch` queries of that
    dataset's own shuffled order (reshuffled when exhausted). Yields [(set index, query row), ...].
    State (rng, cursors) persists across epochs; each iteration yields `steps` batches."""

    def __init__(self, sizes: list[int], batch: int, probs: np.ndarray, steps: int, seed: int):
        self.sizes, self.batch, self.probs, self.steps = list(sizes), batch, probs, steps
        self.rng = np.random.default_rng(seed)
        self.order = [self.rng.permutation(n) for n in self.sizes]
        self.cur = [0] * len(sizes)

    def __len__(self):
        return self.steps

    def _next(self, s: int) -> list[int]:
        if self.cur[s] >= self.sizes[s]:
            self.order[s], self.cur[s] = self.rng.permutation(self.sizes[s]), 0
        b = self.order[s][self.cur[s]:self.cur[s] + self.batch]
        self.cur[s] += len(b)
        return [int(i) for i in b]

    def __iter__(self):
        for _ in range(self.steps):
            s = int(self.rng.choice(len(self.sizes), p=self.probs)) if len(self.sizes) > 1 else 0
            yield [(s, i) for i in self._next(s)]


class TripletData:
    """(set, row) -> (ref uint8, target uint8, instruction, set, ref row, target row)."""

    def __init__(self, sets: list[TrainSet], ip):
        self.sets, self.ip = sets, ip

    def _px(self, bank: Bank, row: int):
        return bank.pix[row] if bank.pix is not None else to_uint8(self.ip, bank.sources[row])

    def __getitem__(self, key):
        s, i = key
        ts = self.sets[s]
        r, t = int(ts.ref[i]), int(ts.tgt[i])
        return self._px(ts.bank, r), self._px(ts.bank, t), ts.queries[i].text, s, r, t


def collate(items):
    import torch
    ref, tgt, txt, s, r, t = zip(*items)
    return (torch.stack(ref), torch.stack(tgt), list(txt), int(s[0]),
            torch.tensor(r, dtype=torch.long), torch.tensor(t, dtype=torch.long))


# ----------------------------------------------------------------------------- encoding + evaluation

class Encoder:
    def __init__(self, model, tokenizer, ip, device, amp: bool):
        import torch
        self.model, self.tok, self.device, self.amp = model, tokenizer, device, amp
        self.mean = torch.tensor(ip.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(ip.image_std, device=device).view(1, 3, 1, 1)
        self.max_len = int(getattr(model.config.text_config, "max_position_embeddings", 77))

    def autocast(self, dtype=None):
        """bf16 for training; evaluation passes float16, the dtype eval_retriever runs BGE-VL in."""
        import torch
        return torch.autocast(device_type="cuda", dtype=dtype or torch.bfloat16, enabled=self.amp)

    def images(self, pix_u8):
        x = (pix_u8.to(self.device, non_blocking=True).float().div_(255) - self.mean) / self.std
        return _feat(self.model.get_image_features(pixel_values=x))

    def texts(self, texts: list[str]):
        t = self.tok(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=self.max_len)
        return _feat(self.model.get_text_features(input_ids=t["input_ids"].to(self.device),
                                                  attention_mask=t["attention_mask"].to(self.device)))

    def raw_images(self, pix_u8, bs: int):
        import torch
        out = []
        with torch.no_grad(), self.autocast(torch.float16):
            for i in range(0, len(pix_u8), bs):
                out.append(self.images(pix_u8[i:i + bs]).float().cpu())
        return torch.cat(out)

    def raw_texts(self, texts: list[str], bs: int):
        import torch
        out = []
        with torch.no_grad(), self.autocast(torch.float16):
            for i in range(0, len(texts), bs):
                out.append(self.texts(texts[i:i + bs]).float().cpu())
        return torch.cat(out)


@dataclass
class EvalSet:
    name: str
    queries: list[Query]
    gt: dict[str, list[str]]
    bank: Bank
    subsets: dict | None = None


def query_embeddings(T, raw_img, queries: list[Query], pos: dict) -> np.ndarray:
    """eval_retriever.encode_queries on precomputed RAW features: per reference normalize(text + image), mean
    over references, re-normalised (a query without a reference uses its text alone)."""
    import torch
    import torch.nn.functional as F
    out = torch.zeros_like(T)
    for n, q in enumerate(queries):
        refs = [pos[r] for r in q.ref_ids if r in pos]
        out[n] = compose(T[n:n + 1].expand(len(refs), -1), raw_img[refs]).sum(0) if refs else F.normalize(T[n], dim=-1)
    return F.normalize(out, dim=-1).numpy().astype(np.float32)


def run_eval(enc: Encoder, es: EvalSet, bs: int) -> dict:
    import torch.nn.functional as F
    from eval_retriever import rank_with_subsets
    enc.model.eval()
    raw = enc.raw_images(es.bank.pix, bs)
    G = F.normalize(raw, dim=-1).numpy().astype(np.float32)
    T = enc.raw_texts([q.text for q in es.queries], bs)
    Q = query_embeddings(T, raw, es.queries, es.bank.pos)
    ranked = rank_with_subsets(Q, G, es.queries, es.bank.ids, es.subsets, k=50)
    gt = {q.qid: es.gt[q.qid] for q in es.queries}
    sub = {q: es.subsets[q] for q in gt if q in es.subsets} if es.subsets else None
    m = evaluate(ranked, gt, sub)
    m["score"] = selection_score(m)
    return {k: round(float(v), 3) for k, v in m.items()}


# ----------------------------------------------------------------------------- main

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="BAAI/BGE-VL-base", help="BAAI/BGE-VL-base | BAAI/BGE-VL-large")
    ap.add_argument("--train-images-root", default=None, help="CIRR train images: <root>/<images.csv location>")
    ap.add_argument("--train-sets", nargs="+", default=["cirr"], help="cirr and/or data/extra/<name> sets")
    ap.add_argument("--images-root", nargs="+", action="append", default=[], metavar="NAME=DIR",
                    help="image folder per train set (cirr defaults to --train-images-root)")
    ap.add_argument("--set-dir", nargs="+", action="append", default=[], metavar="NAME=DIR",
                    help="folder with {queries,gt,images}.csv per set (default data/extra/<name>)")
    ap.add_argument("--set-weights", nargs="+", default=None,
                    help="sampling probability per set: name=w ... or one number per --train-sets entry "
                         "(default: proportional to the number of training queries)")
    ap.add_argument("--steps-per-epoch", type=int, default=None)
    ap.add_argument("--train-source", default="train", choices=["train", "val"],
                    help="val = SMOKE TEST ONLY: train on CIRR val queries/images (leaks val)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=None, help="default 256 (base) / 128 (large)")
    ap.add_argument("--lr-text", type=float, default=1e-5)
    ap.add_argument("--lr-vision", type=float, default=5e-6)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.05, help="warmup steps: fraction of all steps (or >= 1: steps)")
    ap.add_argument("--clip-grad", type=float, default=1.0, help="max grad norm (0 = off)")
    ap.add_argument("--vision-train-blocks", type=int, default=4,
                    help="last N vision blocks trained (+ post-LN + projection); -1 = vision frozen")
    ap.add_argument("--logit-scale-init", type=float, default=None,
                    help="reset logit_scale to ln(this) (default: keep the model's own, ~ln 100)")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (less memory, ~30%% slower)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--pixel-cache", default=None, help="dir for decoded uint8 pixel arrays (reused across runs)")
    ap.add_argument("--no-check-files", action="store_true", help="do not stat every image file up front")
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-frac", type=float, default=0.05)
    ap.add_argument("--dev-seed", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=None, help="smoke: first N training queries per set")
    ap.add_argument("--limit-dev", type=int, default=None, help="smoke: first N train-dev queries")
    ap.add_argument("--limit-val", type=int, default=None, help="smoke: first N val queries (gallery is full)")
    ap.add_argument("--no-val", action="store_true")
    ap.add_argument("--no-eval0", action="store_true", help="skip the zero-shot epoch-0 evaluation")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="model dir (default: eval_retriever's path for <model>-ft)")
    ap.add_argument("--no-caches", action="store_true", help="skip writing the eval_retriever caches")
    ap.add_argument("--cache-batch", type=int, default=None)
    ap.add_argument("--cache-limit", type=int, default=None, help="smoke: eval_retriever --limit")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    import torch
    from transformers import CLIPModel, CLIPProcessor
    import eval_retriever as er

    name = resolve_model(a.model)
    model_id, ft_name, def_batch, def_cache_batch = BASES[name]
    batch = a.batch or def_batch
    out = Path(a.out) if a.out else Path(er.MODELS[ft_name][0])
    if not a.no_caches and out.resolve() != Path(er.MODELS[ft_name][0]).resolve():
        raise SystemExit(f"--out {out} is not where eval_retriever looks ({er.MODELS[ft_name][0]}): add --no-caches")
    if a.train_source == "val" and not a.no_caches:
        log("WARNING: --train-source val (smoke): the caches written below are trained on val, do NOT fuse them")
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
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

    processor = CLIPProcessor.from_pretrained(model_id)
    ip, tok = processor.image_processor, processor.tokenizer

    # --- CIRR (train + train-dev) and val ------------------------------------------------------------------
    t_data = time.time()
    vbank = None
    val_gt, val_subsets = load_cirr_official(DATA / "cirr_official" / "cap.rc2.val.json")
    if a.train_source == "val":
        vbank = val_bank()
        cq, cgt, cbank = load_queries(CODABENCH / "public-inputs" / "queries.csv"), val_gt, vbank
        cmiss = 0
    else:
        if "cirr" not in images_roots:
            raise SystemExit("--train-images-root (or --images-root cirr=DIR) is required")
        d = set_dir("cirr", set_dirs)
        cbank, cmiss = folder_bank(d / "images.csv", Path(images_roots["cirr"]), not a.no_check_files)
        cq, cgt = load_queries(d / "queries.csv"), load_gt(d / "gt.csv")
    if cmiss:
        log(f"WARNING: {cmiss} CIRR train images missing under {images_roots.get('cirr')}")
    ckeep, cdrop = usable(cq, cgt, cbank)
    if not ckeep:
        raise SystemExit(f"no usable CIRR queries ({cdrop})")
    from train_combiner import split_by_reference  # same train-dev split as the Combiner
    tr_idx, dev_idx = split_by_reference(ckeep, a.dev_frac, a.dev_seed)
    cirr_all = TrainSet("cirr", ckeep, {q.qid: cgt[q.qid] for q in ckeep}, cbank)
    cirr_train = cirr_all.subset(tr_idx[: a.limit_train] if a.limit_train else tr_idx)
    dev_q = [ckeep[i] for i in dev_idx][: a.limit_dev] if a.limit_dev else [ckeep[i] for i in dev_idx]
    predecode(cbank, ip, a.workers, "cirr-val" if a.train_source == "val" else "cirr-train", a.pixel_cache)
    evals: dict[str, EvalSet] = {}
    if dev_q:
        evals["dev"] = EvalSet("dev", dev_q, {q.qid: cgt[q.qid] for q in dev_q}, cbank)
    if not a.no_val:
        if vbank is None:
            vbank = val_bank()
        if vbank.pix is None:
            predecode(vbank, ip, a.workers, "cirr-val", a.pixel_cache)
        vq = [q for q in load_queries(CODABENCH / "public-inputs" / "queries.csv") if q.qid in val_gt]
        vq = vq[: a.limit_val] if a.limit_val else vq
        evals["val"] = EvalSet("val", vq, {q.qid: val_gt[q.qid] for q in vq}, vbank, val_subsets)
    select_on = "dev" if "dev" in evals else ("val" if "val" in evals else None)
    if select_on != "dev":
        log(f"WARNING: no train-dev split: selecting on {select_on or 'the last epoch'}")

    # --- extra train sets (streamed) ----------------------------------------------------------------------
    sets: list[TrainSet] = []
    drops = {"cirr": {**cdrop, "missing_files": cmiss}}
    for s in a.train_sets:
        if s == "cirr":
            sets.append(cirr_train)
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
        sets.append(TrainSet(s, keep, {q.qid: sgt[q.qid] for q in keep}, bank))
    sizes = [len(ts.queries) for ts in sets]
    probs = set_probs([ts.name for ts in sets], sizes, a.set_weights)
    steps = a.steps_per_epoch or sum(math.ceil(n / batch) for n in sizes)
    log(f"data ready in {time.time() - t_data:.0f}s: train sets "
        + ", ".join(f"{ts.name}={n} (p={p:.3f}{', streamed' if ts.bank.pix is None else ''})"
                    for ts, n, p in zip(sets, sizes, probs))
        + f"; train-dev {len(dev_q)} (gallery {len(cbank.ids)}); val {len(evals['val'].queries) if 'val' in evals else 0}"
        + f"; dropped {drops}; {steps} steps/epoch x {a.epochs}, batch {batch}")

    # --- model --------------------------------------------------------------------------------------------
    model, info = CLIPModel.from_pretrained(model_id, dtype=torch.float32, output_loading_info=True)
    bad = list(info.get("missing_keys", [])) + list(info.get("unexpected_keys", []))
    if bad:
        raise SystemExit(f"{model_id}: checkpoint does not match CLIPModel ({bad[:5]})")
    if a.logit_scale_init:
        with torch.no_grad():
            model.logit_scale.fill_(math.log(a.logit_scale_init))
    params = set_trainable(model, a.vision_train_blocks)
    model.to(device)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    max_scale = math.log(100.0)
    groups = {("text", True): [], ("text", False): [], ("vision", True): [], ("vision", False): []}
    for n_, p in model.named_parameters():
        if not p.requires_grad:
            continue
        tower = "vision" if n_.startswith(("vision_model", "visual_projection")) else "text"
        groups[(tower, p.ndim >= 2 and "logit_scale" not in n_)].append(p)
    opt = torch.optim.AdamW([{"params": ps, "lr": a.lr_text if tw == "text" else a.lr_vision,
                              "weight_decay": a.wd if dec else 0.0}
                             for (tw, dec), ps in groups.items() if ps], betas=(0.9, 0.98), eps=1e-6)
    total = a.epochs * steps
    warm = int(a.warmup) if a.warmup >= 1 else int(round(a.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm
        else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    enc = Encoder(model, tok, ip, torch.device(device), amp=cuda)
    log(f"{model_id}: {params['total']:,} params, {params['trainable']:,} trainable "
        f"({params['trainable_vision']:,} vision, last {a.vision_train_blocks} blocks), "
        f"logit scale {model.logit_scale.exp().item():.1f}, warmup {warm}/{total} steps, device {device} ({gpu_name()})")

    from torch.utils.data import DataLoader
    sampler = MixedBatches(sizes, batch, probs, steps, a.seed)
    streamed = any(ts.bank.pix is None for ts in sets)
    workers = a.workers if streamed else 0  # pre-decoded CIRR: index the RAM tensor in-process
    loader = DataLoader(TripletData(sets, ip), batch_sampler=sampler, collate_fn=collate, num_workers=workers,
                        pin_memory=cuda, persistent_workers=workers > 0)

    # --- train --------------------------------------------------------------------------------------------
    config = {k: v for k, v in vars(a).items()}
    config.update(model_id=model_id, ft_name=ft_name, batch=batch, steps_per_epoch=steps, warmup_steps=warm,
                  set_probs={ts.name: round(float(p), 4) for ts, p in zip(sets, probs)})
    out.mkdir(parents=True, exist_ok=True)
    hist, best, best_ep, best_m = [], -1.0, None, None
    t_train = 0.0
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    def meta(final: bool) -> dict:
        return {"model_id": model_id, "ft_name": ft_name, "config": config, "params": params,
                "train_sets": dict(zip([ts.name for ts in sets], sizes)), "n_train_dev": len(dev_q),
                "n_val": len(evals["val"].queries) if "val" in evals else 0, "train_gallery": len(cbank.ids),
                "dropped": drops, "select_on": select_on, "best_epoch": best_ep, "best": best_m,
                "train_seconds": round(t_train, 1),
                "peak_gpu_mem_gib": round(torch.cuda.max_memory_allocated() / GIB, 3) if cuda else None,
                "gpu": gpu_name(), "final": final, "history": hist,
                "smoke_trained_on_val": a.train_source == "val"}

    def evaluate_all():
        t = time.time()
        m = {k: run_eval(enc, es, a.eval_batch) for k, es in evals.items()}
        return m, time.time() - t

    def header():
        parts = [" ep", "   loss", " scale"]
        if "dev" in evals:
            parts.append("dev " + " ".join(f"{c:>6}" for c in DEV_COLS))
        if "val" in evals:
            parts.append("val " + " ".join(f"{c:>6}" for c in VAL_COLS))
        return " | ".join(parts + ["train s", "eval s"])

    def row(ep, loss, m, tr_s, ev_s):
        parts = [f"{ep:>3}", f"{loss:7.4f}" if loss == loss else "      -", f"{model.logit_scale.exp().item():6.1f}"]
        if "dev" in m:
            parts.append("    " + " ".join(f"{m['dev'].get(c, float('nan')):6.2f}" for c in DEV_COLS))
        if "val" in m:
            parts.append("    " + " ".join(f"{m['val'].get(c, float('nan')):6.2f}" for c in VAL_COLS))
        return " | ".join(parts + [f"{tr_s:7.1f}", f"{ev_s:6.1f}"])

    def consider(ep, m):
        nonlocal best, best_ep, best_m
        sc = m[select_on]["score"] if select_on else float(ep)
        if sc > best:
            best, best_ep, best_m = sc, ep, m
            model.save_pretrained(out)
            processor.save_pretrained(out)
            write_json(out / "finetune.json", meta(False))

    log(header())
    if not a.no_eval0:
        m, ev_s = evaluate_all()
        hist.append({"epoch": 0, "loss": None, "eval_seconds": round(ev_s, 1), **m})
        log(row(0, float("nan"), m, 0.0, ev_s))
        consider(0, m)
    step = 0
    for ep in range(1, a.epochs + 1):
        model.train()
        t0 = time.time()
        tot, cnt, per_set = 0.0, 0, {}
        for ref_px, tgt_px, texts, s, r, t in loader:
            # encode each distinct image of the batch once (rows of one set share a bank)
            ids = torch.cat([r, t])
            uniq, inv = torch.unique(ids, return_inverse=True)
            first = torch.zeros(len(uniq), dtype=torch.long).scatter_(0, inv, torch.arange(len(ids)))
            px = torch.cat([ref_px, tgt_px])[first]
            with enc.autocast():
                img = enc.images(px)
                txt = enc.texts(texts)
            B = len(texts)
            q = compose(txt, img[inv[:B]])
            tv = torch.nn.functional.normalize(img[inv[B:]].float(), dim=-1)
            loss = contrastive_loss(q, tv, model.logit_scale.exp(), t.to(device), r.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if a.clip_grad:
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], a.clip_grad)
            opt.step()
            sched.step()
            step += 1
            with torch.no_grad():
                model.logit_scale.clamp_(0, max_scale)
            li = loss.item()
            tot += li * B
            cnt += B
            ps = per_set.setdefault(sets[s].name, [0.0, 0])
            ps[0] += li * B
            ps[1] += B
        if cuda:
            torch.cuda.synchronize()
        tr_s = time.time() - t0
        t_train += tr_s
        m, ev_s = evaluate_all()
        hist.append({"epoch": ep, "loss": tot / max(cnt, 1), "step": step,
                     "loss_per_set": {k: v[0] / max(v[1], 1) for k, v in per_set.items()},
                     "logit_scale": model.logit_scale.exp().item(), "lr_text": sched.get_last_lr()[0],
                     "train_seconds": round(tr_s, 1), "eval_seconds": round(ev_s, 1), **m})
        log(row(ep, tot / max(cnt, 1), m, tr_s, ev_s))
        consider(ep, m)

    info_ = meta(True)
    write_json(out / "finetune.json", info_)
    bm = best_m or {}
    log(f"best epoch {best_ep} (select on {select_on}); train {t_train:.0f}s, peak GPU {info_['peak_gpu_mem_gib']} GiB"
        f" -> {out}")
    v = bm.get("val")
    if v:
        log(f"best epoch val (training-loop eval, fp16 autocast): R@1={v['R@1']:.2f} R@5={v['R@5']:.2f} R@10={v['R@10']:.2f} "
            f"R@50={v['R@50']:.2f} mAP@10={v['mAP@10']:.2f} Rsub@1={v.get('Rsub@1', float('nan')):.2f}")

    # --- caches for fuse_extra via eval_retriever (same code path as the zero-shot models) -----------------
    final, src = v, "training-loop eval of the best epoch"
    if not a.no_caches:
        del loader, opt, model, enc
        if cuda:
            torch.cuda.empty_cache()
        args = ["--model", ft_name, "--batch", str(a.cache_batch or def_cache_batch), "--device", device]
        if a.cache_limit:
            args += ["--limit", str(a.cache_limit)]
        log(f"writing caches: eval_retriever {' '.join(args)}")
        final, src = er.main(args), f"eval_retriever caches (cache/{er.cache_tag(ft_name)})"
        info_["cache_metrics"] = final
        write_json(out / "finetune.json", info_)
    if final:
        print(f"FT {name} val R@1={final['R@1']:.2f} R@5={final['R@5']:.2f} R@10={final['R@10']:.2f} "
              f"R@50={final['R@50']:.2f} mAP@10={final['mAP@10']:.2f} Rsub@1={final.get('Rsub@1', float('nan')):.2f}"
              f" (best epoch {best_ep}; {src})", flush=True)
    return info_


if __name__ == "__main__":
    main()
