r"""Embed train images and instructions with the SigLIP retriever, for scripts/train_combiner.py.

    python scripts/embed_train.py --images-root /content/cirr_train [--config configs/default.yaml]
        [--override retriever.model_id=...] [--batch-size 64] [--dtype bfloat16] [--limit N]
    python scripts/embed_train.py --train-sets cirr fiq lasco \
        --images-root /content/cirr_train --images-root extras=/content/extra [fiq=/other/root ...]

--train-sets (default: cirr) names the train sets. cirr reads data/codabench/train-data; any other name reads
data/extra/<name>/ (written by scripts/fetch_extra_data.py; override with --data-dir name=DIR).
--images-root (repeatable): a plain PATH is the cirr root (the old single-root behaviour); name=PATH sets one set's
root; extras=PATH is the root of every non-cirr set without its own entry. images.csv locations are relative to it.

CIRR's root holds the train images as train/<n>/<name>.jpg (M-BEIR JPEGs). data/codabench/train-data/images.csv
lists .png locations; each is looked up as .jpg first, then as listed (.png), then any file with the same stem.
Missing images are skipped (counted and warned); train_combiner drops queries that need them.

Outputs per set (same tag and formats as run_pipeline's public caches; cirr keeps its original names):
  $CIR_ROOT/cache/<retriever tag>/index_train.npz, index_train_<name>.npz       {ids, emb float16} (cir.index)
  $CIR_ROOT/cache/<retriever tag>/instr_emb_train.npy, instr_emb_train_<name>.npy  float32 [Q, D] + .meta.json
Resumable: images are checkpointed to index_*.partial.npz every --save-every images; instructions whose
text is already cached are not re-encoded. Copy the images to local disk first; reading 17K files from Drive is slow.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_pipeline import (CODABENCH, REPO, CachePaths, apply_overrides, load_emb, log,  # noqa: E402
                          save_emb, write_json)
from cir.config import load_config  # noqa: E402
from cir.data import load_image_index, load_queries  # noqa: E402

TRAIN_DIR = CODABENCH / "train-data"
EXTRA_DIR = REPO / "data" / "extra"
EXTRAS_KEY = "extras"  # --images-root extras=PATH: root of every non-cirr set without its own entry


def set_csv_dir(name: str, data_dirs: dict[str, str] | None = None) -> Path:
    """Folder with a train set's queries.csv, gt.csv and images.csv."""
    if data_dirs and name in data_dirs:
        return Path(data_dirs[name])
    return TRAIN_DIR if name == "cirr" else EXTRA_DIR / name


def set_cache(cfg: dict, name: str) -> CachePaths:
    """Cache paths of a train set: cirr keeps index_train.npz / instr_emb_train.npy, others get a _<name> suffix."""
    return CachePaths(cfg, "train" if name == "cirr" else f"train_{name}")


def parse_named(values: list[str], plain_key: str | None = None, what: str = "value") -> dict[str, str]:
    """['name=VALUE', 'PATH', ...] -> {name: VALUE}; a value without a name= prefix goes to plain_key."""
    out: dict[str, str] = {}
    for v in values:
        k, sep, rest = v.partition("=")
        if sep and re.fullmatch(r"[A-Za-z0-9_\-]+", k):
            out[k] = rest
        elif plain_key is not None:
            out[plain_key] = v
        else:
            raise SystemExit(f"expected name=VALUE for {what}, got {v!r}")
    return out


def images_root_for(name: str, roots: dict[str, str]) -> Path | None:
    r = roots.get(name) or (roots.get(EXTRAS_KEY) if name != "cirr" else None)
    return Path(r) if r else None


def resolve_image(root: Path, location: str) -> Path | None:
    """.png location -> .jpg if present, else the listed file, else any file with the same stem; None if absent."""
    rel = Path(location.lstrip("/"))
    for cand in (root / rel.with_suffix(".jpg"), root / rel, root / rel.with_suffix(".jpeg")):
        if cand.exists():
            return cand
    d = root / rel.parent
    if d.is_dir():
        hits = sorted(d.glob(rel.stem + ".*"))
        if hits:
            return hits[0]
    return None


def _save_npz(path: Path, ids: list[str], emb: np.ndarray):
    """Atomic npz write in cir.index format (file handle: np.savez would otherwise append ".npz")."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, ids=np.array(ids, dtype=str), emb=emb.astype(np.float16))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _load_npz(path: Path) -> tuple[list[str], np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return [str(x) for x in z["ids"]], z["emb"].astype(np.float16)


def embed_images(enc, items: list[tuple[str, Path]], out: Path, batch_size: int, save_every: int,
                 workers: int = 8) -> dict:
    """Encode (id, file) pairs -> out (npz). Resumes from out.partial.npz. Returns stats."""
    from PIL import Image

    partial = out.with_name(out.stem + ".partial.npz")
    done_ids: list[str] = []
    chunks: list[np.ndarray] = []
    start = partial if partial.exists() else out if out.exists() else None
    if start is not None:  # resume (an existing full index only gains the images it lacks)
        done_ids, e = _load_npz(start)
        chunks.append(e)
        log(f"resuming from {start}: {len(done_ids)} images already embedded")
    done = set(done_ids)
    todo = [(i, f) for i, f in items if i not in done]

    def load(f: Path):
        try:
            with Image.open(f) as im:
                return im.convert("RGB")
        except Exception as e:  # noqa: BLE001 - a corrupt file is skipped, not fatal
            log(f"WARNING: cannot read {f} ({type(e).__name__}: {e}); skipped")
            return None

    t0, n_new, n_bad, since_save = time.time(), 0, 0, 0
    with ThreadPoolExecutor(max_workers=workers) as pool:  # decode the next batch while the GPU encodes
        batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
        nxt = pool.map(load, [f for _, f in batches[0]]) if batches else None
        for b, batch in enumerate(batches):
            loaded = list(nxt)
            if b + 1 < len(batches):
                nxt = pool.map(load, [f for _, f in batches[b + 1]])
            ok = [(i, im) for (i, _), im in zip(batch, loaded) if im is not None]
            n_bad += len(batch) - len(ok)
            if ok:
                chunks.append(enc.encode_images([im for _, im in ok], batch_size=batch_size).astype(np.float16))
                done_ids.extend(i for i, _ in ok)
            n_new += len(batch)
            since_save += len(batch)
            if since_save >= save_every and b + 1 < len(batches):
                _save_npz(partial, done_ids, np.concatenate(chunks))
                chunks = [np.concatenate(chunks)]
                since_save = 0
                rate = n_new / (time.time() - t0)
                log(f"images {len(done_ids)}/{len(items)} ({rate:.1f} img/s), checkpoint {partial.name}")
    emb = np.concatenate(chunks) if chunks else np.zeros((0, enc.dim), np.float16)
    _save_npz(out, done_ids, emb)
    if partial.exists():
        partial.unlink()
    return {"n": len(done_ids), "n_new": n_new, "n_unreadable": n_bad, "seconds": time.time() - t0}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images-root", nargs="+", action="append", default=[], metavar="[NAME=]PATH",
                    help="PATH (cirr), NAME=PATH, or extras=PATH (all non-cirr sets); repeatable")
    ap.add_argument("--train-sets", nargs="+", default=["cirr"], help="cirr and/or names under data/extra")
    ap.add_argument("--data-dir", nargs="+", action="append", default=[], metavar="NAME=DIR",
                    help="CSV folder of a set (default: cirr -> data/codabench/train-data, else data/extra/NAME)")
    ap.add_argument("--config", default=str(REPO / "configs" / "default.yaml"))
    ap.add_argument("--override", nargs="+", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--batch-size", type=int, default=64, help="image batch")
    ap.add_argument("--text-batch-size", type=int, default=256)
    ap.add_argument("--save-every", type=int, default=2048, help="checkpoint the image index every N images")
    ap.add_argument("--workers", type=int, default=8, help="image decoding threads")
    ap.add_argument("--limit", type=int, default=None, help="only the first N images/queries per set (smoke test)")
    ap.add_argument("--skip-images", action="store_true")
    ap.add_argument("--skip-text", action="store_true")
    a = ap.parse_args(argv)

    import torch
    from cir.index import SigLIPEncoder, load_index

    cfg = apply_overrides(load_config(a.config), [x for g in a.override for x in g])
    roots = parse_named([x for g in a.images_root for x in g], plain_key="cirr", what="--images-root")
    data_dirs = parse_named([x for g in a.data_dir for x in g], what="--data-dir")
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not a.skip_images:
        lacking = [n for n in a.train_sets if images_root_for(n, roots) is None]
        if lacking:
            raise SystemExit(f"no --images-root for {lacking} (use PATH for cirr, NAME=PATH or extras=PATH)")

    enc = None

    def encoder():
        nonlocal enc
        if enc is None:
            t = time.time()
            enc = SigLIPEncoder(cfg["retriever"]["model_id"], device=device, dtype=getattr(torch, a.dtype))
            log(f"loaded {enc_id} on {enc.device} ({enc.dtype}) in {time.time() - t:.1f}s")
        return enc

    enc_id = cfg["retriever"]["model_id"]
    for name in a.train_sets:
        paths = set_cache(cfg, name)
        d = set_csv_dir(name, data_dirs)
        for f in ("images.csv", "queries.csv"):
            if not (d / f).exists():
                raise SystemExit(f"[{name}] missing {d / f}" + ("" if name == "cirr" else
                                 f": run scripts/fetch_extra_data.py --dataset {name} first"))
        index = load_image_index(d / "images.csv")
        queries = load_queries(d / "queries.csv")
        if a.limit:
            index, queries = index[: a.limit], queries[: a.limit]
        log(f"[{name}] {len(index)} images, {len(queries)} queries from {d}")

        if not a.skip_images:
            root = images_root_for(name, roots)
            items, missing = [], []
            for i, loc in index:
                f = resolve_image(root, loc)
                if f is None:
                    missing.append(i)
                else:
                    items.append((i, f))
            if missing:
                log(f"WARNING: [{name}] {len(missing)}/{len(index)} train images not found under {root} "
                    f"(e.g. {missing[:3]}); they are skipped")
            if not items:
                raise SystemExit(f"[{name}] no train images found under {root}"
                                 + (" (expected train/<n>/<name>.jpg)" if name == "cirr" else ""))
            have = set(load_index(paths.index)[0]) if paths.index.exists() else set()
            if {i for i, _ in items} <= have:
                log(f"[{name}] images cached: {paths.index} has all {len(items)} found images")
            else:
                cuda = device == "cuda"
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                stats = embed_images(encoder(), items, paths.index, a.batch_size, a.save_every, a.workers)
                stats.update(model_id=paths.ret_id, dtype=a.dtype, n_missing=len(missing), images_root=str(root),
                             train_set=name, peak_mem_gb=torch.cuda.max_memory_allocated() / 1024**3 if cuda else 0.0)
                write_json(paths.index_stats, stats)
                log(f"[{name}] images: {stats['n']} embedded ({stats['n_new']} new, {stats['seconds']:.0f}s, "
                    f"{len(missing)} missing) -> {paths.index}")

        if not a.skip_text:
            rows, txt = load_emb(paths.instr_emb)
            todo = [q for q in queries if txt.get(q.qid) != q.text or q.qid not in rows]
            if todo:
                t = time.time()
                emb = encoder().encode_texts([q.text for q in todo], batch_size=a.text_batch_size)
                for q, e in zip(todo, emb):
                    rows[q.qid], txt[q.qid] = e, q.text
                save_emb(paths.instr_emb, rows, txt)
                log(f"[{name}] instructions: {len(todo)} encoded in {time.time() - t:.0f}s -> {paths.instr_emb}")
            else:
                log(f"[{name}] instructions cached: {paths.instr_emb} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
