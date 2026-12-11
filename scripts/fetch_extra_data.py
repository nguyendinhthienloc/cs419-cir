r"""Fetch an extra public CIR training set and write it in the CIRR train (Codabench) CSV format.

    python scripts/fetch_extra_data.py --dataset fiq|lasco|megapairs|ultraedit --out-images DIR [--max-triplets N]
        [--seed 0] [--workers 16] [--download-dir DIR] [--source PATH] [--stream] [--out-csv DIR]

Writes data/extra/<name>/ (or --out-csv):
  queries.csv  input_id,instruction,reference_image_id,reference_image_id_2   (ids like fiq:train:q:0)
  gt.csv       query_index,retrieved_image_id
  images.csv   image_id,location            (location relative to --out-images; ids like fiq:img:B008BHCT58)
  fetch_stats.json
Images go to DIR/<name>/... . Triplets are deduplicated on (reference, target, lower-cased text); triplets whose
reference equals the target, with empty text, or whose images cannot be obtained are skipped. --max-triplets takes
a seeded random subset (fiq, lasco) or the first N pairs of the shard stream (megapairs, ultraedit).
Re-running skips images already on disk.

Datasets (never PinPoint, never CIRR val):
  fiq        FashionIQ train (dress/shirt/toptee), 18,000 triplets, images from the HF mirror
             NeuralSurvivor/FashionIQAndShoe (fashionIQ_dataset.zip, 658 MB, 74,381 images). Annotations CDLA.
             The two captions of a triplet are joined into one query, "cap1 and cap2" (CLIP4Cir/BLIP4CIR practice),
             so a triplet is not counted twice. --fiq-splits train,val also adds FashionIQ val (not our leaderboard).
             --stream reads only the needed zip members over HTTP (smoke tests).
  lasco      LaSCo train (Levy et al., AAAI 2024; github.com/levymsn/LaSCo), 359,268 triplets on 81,652 COCO
             train2014 images. Annotation json (75 MB) from GitHub; images from images.cocodataset.org, one file
             each (--image-mode files, default for <= 20,000 images) or via train2014.zip (13.5 GB, --image-mode zip
             or --coco-zip PATH for a local copy).
  megapairs  MegaPairs (BAAI; HF tag CC-BY-4.0, annotations MIT per the BGE-VL cards). The original
             JUNJIE99/MegaPairs is GATED (auto-approved terms, research use) and ships one 775 GB tar + a 17 GB
             jsonl, so a subset is impractical there. We stream the ungated, self-contained Arrow repack
             86Cao/MegaPairs-Standard (1,751 shards of ~1 GB, ~15.2M pairs, 512 px JPEGs; tagged Apache-2.0) in
             order from --first-shard and keep the first --max-triplets pairs (default 200,000; the shards are
             already shuffled). One of the 3-5 query texts per pair is picked at random (--texts-per-pair to keep
             more). Whether to accept the original's terms first is the user's decision.
  ultraedit  UltraEdit 500K (BleachNick/UltraEdit_500k, CC-BY-4.0, ungated; 390 parquet shards, ~390 KB/row):
             (source image, edit instruction, edited image). Filtered to real, scene-preserving edits
             (clip_sim_dir >= --ue-min-dir, --ue-min-img-sim <= clip_sim_image <= --ue-max-img-sim) and without
             style-transfer prompts; first --max-triplets kept (default 100,000). Identical source images share
             one id (content hash).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXTRA = REPO / "data" / "extra"
PREFIX = {"fiq": "fiq", "lasco": "lasco", "megapairs": "mp", "ultraedit": "ue"}

FIQ_REPO, FIQ_FILE, FIQ_ROOT = "NeuralSurvivor/FashionIQAndShoe", "fashionIQ_dataset.zip", "fashionIQ_dataset"
FIQ_CATEGORIES = ("dress", "shirt", "toptee")
LASCO_URL = "https://raw.githubusercontent.com/levymsn/LaSCo/main/downloads/lasco_train.json"
COCO_URL = "http://images.cocodataset.org/"            # + train2014/COCO_train2014_000000123456.jpg
COCO_ZIP_URL = COCO_URL + "zips/train2014.zip"
MP_REPO = "86Cao/MegaPairs-Standard"
UE_REPO = "BleachNick/UltraEdit_500k"


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass
class Triplet:
    ref: str      # image key (without prefix)
    text: str
    target: str


def dedupe(triplets: list[Triplet]) -> tuple[list[Triplet], dict]:
    seen, out, drop = set(), [], {"duplicate": 0, "ref_is_target": 0, "empty_text": 0}
    for t in triplets:
        text = " ".join(t.text.split())
        if not text:
            drop["empty_text"] += 1
            continue
        if t.ref == t.target:
            drop["ref_is_target"] += 1
            continue
        key = (t.ref, t.target, text.lower())
        if key in seen:
            drop["duplicate"] += 1
            continue
        seen.add(key)
        out.append(Triplet(t.ref, text, t.target))
    return out, drop


def sample(triplets: list[Triplet], n: int | None, seed: int) -> list[Triplet]:
    """Seeded random subset of size n, kept in the original order."""
    if not n or n >= len(triplets):
        return triplets
    keep = sorted(random.Random(seed).sample(range(len(triplets)), n))
    return [triplets[i] for i in keep]


def write_set(name: str, triplets: list[Triplet], locations: dict[str, str], out_dir: Path, stats: dict) -> dict:
    """Keep triplets whose two images are in `locations` (key -> path relative to --out-images); write the CSVs."""
    p = PREFIX[name]
    kept = [t for t in triplets if t.ref in locations and t.target in locations]
    used: dict[str, str] = {}
    for t in kept:
        for k in (t.ref, t.target):
            used.setdefault(k, locations[k])
    out_dir.mkdir(parents=True, exist_ok=True)

    def w(fname, header, rows):
        tmp = out_dir / (fname + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            cw = csv.writer(f)
            cw.writerow(header)
            cw.writerows(rows)
        os.replace(tmp, out_dir / fname)

    w("queries.csv", ["input_id", "instruction", "reference_image_id", "reference_image_id_2"],
      ([f"{p}:train:q:{k}", t.text, f"{p}:img:{t.ref}", ""] for k, t in enumerate(kept)))
    w("gt.csv", ["query_index", "retrieved_image_id"], ([f"{p}:train:q:{k}", f"{p}:img:{t.target}"]
                                                        for k, t in enumerate(kept)))
    w("images.csv", ["image_id", "location"], ([f"{p}:img:{k}", loc] for k, loc in used.items()))
    stats = {**stats, "dataset": name, "n_queries": len(kept), "n_images": len(used),
             "dropped_missing_image": len(triplets) - len(kept)}
    (out_dir / "fetch_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    log(f"{name}: {len(kept)} triplets, {len(used)} images -> {out_dir} "
        f"({len(triplets) - len(kept)} dropped for missing images)")
    return stats


def http_get(url: str, dest: Path, retries: int = 3, timeout: int = 60) -> bool:
    """Download url -> dest atomically; False after `retries` failures."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".part{threading.get_ident()}")
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cir-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(tmp, dest)
            return True
        except Exception as e:  # noqa: BLE001 - retried, then reported as missing
            if k == retries - 1:
                log(f"WARNING: {url}: {type(e).__name__}: {e}")
            time.sleep(1 + 2 * k)
    if tmp.exists():
        tmp.unlink()
    return False


def extract_members(z: zipfile.ZipFile, wanted: dict[str, Path], workers: int = 1) -> set[str]:
    """Extract zip members (member name -> destination); returns the member names now on disk."""
    names = set(z.namelist())
    ok = set()
    todo = []
    for m, dest in wanted.items():
        if dest.exists():
            ok.add(m)
        elif m in names:
            todo.append((m, dest))
    t0 = time.time()
    for n, (m, dest) in enumerate(todo, 1):  # ZipFile is not thread-safe on one handle: sequential
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(z.read(m))
        os.replace(tmp, dest)
        ok.add(m)
        if n % 5000 == 0:
            log(f"  extracted {n}/{len(todo)} ({n / (time.time() - t0):.0f}/s)")
    return ok


# ----------------------------------------------------------------------------- FashionIQ

def fiq_instruction(captions: list[str]) -> str:
    c = [x.strip(" .?,") for x in captions if x and x.strip(" .?,")]
    if not c:
        return ""
    return c[0] if len(c) == 1 else f"{c[0]} and {c[1]}"


def fiq_triplets(captions: dict[str, list[dict]]) -> list[Triplet]:
    """{'dress.train': [{'target','candidate','captions'}...], ...} -> triplets (category order kept)."""
    out = []
    for key in sorted(captions):
        for x in captions[key]:
            out.append(Triplet(x["candidate"], fiq_instruction(x["captions"]), x["target"]))
    return out


def _open_hf_file(repo: str, fname: str, a, stream: bool):
    """Local file object for a file of a HF dataset repo: --source, a streamed handle, or a download."""
    if a.source:
        return open(a.source, "rb")
    if stream:
        from huggingface_hub import HfFileSystem
        return HfFileSystem().open(f"datasets/{repo}/{fname}", "rb", block_size=128 << 10)  # small members
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(repo, fname, repo_type="dataset", local_dir=str(a.download_dir / repo.replace("/", "__")))
    return open(p, "rb")


def fetch_fiq(a) -> dict:
    splits = [s.strip() for s in a.fiq_splits.split(",") if s.strip()]
    with _open_hf_file(FIQ_REPO, FIQ_FILE, a, a.stream) as fh:
        z = zipfile.ZipFile(fh)
        caps = {f"{c}.{s}": json.loads(z.read(f"{FIQ_ROOT}/captions/cap.{c}.{s}.json"))
                for c in FIQ_CATEGORIES for s in splits}
        raw = fiq_triplets(caps)
        trip, drop = dedupe(raw)
        trip = sample(trip, a.max_triplets, a.seed)
        keys = sorted({k for t in trip for k in (t.ref, t.target)})
        rel = {k: f"fiq/images/{k}.jpg" for k in keys}
        log(f"fiq: {len(raw)} raw triplets, {len(trip)} after dedupe/sampling, {len(keys)} images to extract")
        got = extract_members(z, {f"{FIQ_ROOT}/images/{k}.jpg": a.out_images / rel[k] for k in keys})
    locations = {k: rel[k] for k in keys if f"{FIQ_ROOT}/images/{k}.jpg" in got}
    return write_set("fiq", trip, locations, a.out_csv, {
        "source": f"hf://datasets/{FIQ_REPO}/{FIQ_FILE}", "splits": splits, "n_raw": len(raw), "dedupe": drop,
        "instruction": "captions joined as 'cap1 and cap2' (one query per triplet)",
        "license": "FashionIQ annotations CDLA; images Amazon product photos (research use)"})


# ----------------------------------------------------------------------------- LaSCo

def lasco_triplets(rows: list[dict]) -> tuple[list[Triplet], dict[str, str]]:
    """LaSCo json -> triplets + {image key: COCO relative path}."""
    trip, paths = [], {}
    for x in rows:
        (qi, qp), (ti, tp) = x["query-image"], x["target-image"]
        q, t = str(qi), str(ti)
        paths[q], paths[t] = qp, tp
        trip.append(Triplet(q, x["query-text"], t))
    return trip, paths


def fetch_lasco(a) -> dict:
    ann = Path(a.source) if a.source else a.download_dir / "lasco" / "lasco_train.json"
    if not ann.exists():
        log(f"downloading {LASCO_URL}")
        if not http_get(LASCO_URL, ann):
            raise SystemExit(f"cannot download {LASCO_URL}")
    raw, coco = lasco_triplets(json.loads(ann.read_text(encoding="utf-8")))
    trip, drop = dedupe(raw)
    trip = sample(trip, a.max_triplets, a.seed)
    keys = sorted({k for t in trip for k in (t.ref, t.target)})
    rel = {k: "lasco/" + coco[k] for k in keys}
    need = [k for k in keys if not (a.out_images / rel[k]).exists()]
    mode = a.image_mode
    if mode == "auto":
        mode = "zip" if (a.coco_zip or len(need) > 20000) else "files"
    log(f"lasco: {len(raw)} raw triplets, {len(trip)} after dedupe/sampling, {len(keys)} images "
        f"({len(need)} to fetch, mode {mode})")
    if need and mode == "files":
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as pool:
            res = list(pool.map(lambda k: http_get(COCO_URL + coco[k], a.out_images / rel[k]), need))
        log(f"  {sum(res)}/{len(need)} COCO images downloaded in {time.time() - t0:.0f}s")
    elif need:
        zp = Path(a.coco_zip) if a.coco_zip else a.download_dir / "coco" / "train2014.zip"
        if not zp.exists():
            log(f"downloading {COCO_ZIP_URL} (13.5 GB) -> {zp}")
            if not http_get(COCO_ZIP_URL, zp, timeout=600):
                raise SystemExit(f"cannot download {COCO_ZIP_URL}")
        with zipfile.ZipFile(zp) as z:
            extract_members(z, {coco[k]: a.out_images / rel[k] for k in need})
    locations = {k: rel[k] for k in keys if (a.out_images / rel[k]).exists()}
    return write_set("lasco", trip, locations, a.out_csv, {
        "source": LASCO_URL + " + COCO train2014", "n_raw": len(raw), "dedupe": drop,
        "license": "LaSCo (VQA2.0-derived, MIT repo); COCO images under Flickr CC licenses / COCO terms"})


# ----------------------------------------------------------------------------- MegaPairs

def mp_key(path: str) -> str:
    return Path(path).stem


def mp_rel(key: str) -> str:
    return f"megapairs/{key[:4]}/{key}.jpg"


def mp_rows_to_triplets(rows, shard: int, start: int, seed: int, texts_per_pair: int, out_images: Path):
    """Arrow rows -> triplets; image bytes written to out_images (skipped if present)."""
    out = []
    for j, x in enumerate(rows):
        qi, ti, texts = x.get("query_image") or {}, x.get("target_image") or {}, [t for t in (x.get("query_texts") or []) if t and t.strip()]
        if not qi.get("bytes") or not ti.get("bytes") or not texts:
            continue
        q, t = mp_key(qi["path"]), mp_key(ti["path"])
        for k, im in ((q, qi), (t, ti)):
            dest = out_images / mp_rel(k)
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + f".part{threading.get_ident()}")
                tmp.write_bytes(im["bytes"])
                os.replace(tmp, dest)
        rng = random.Random(f"{seed}:{shard}:{start + j}")
        for text in rng.sample(texts, min(texts_per_pair, len(texts))):
            out.append(Triplet(q, text, t))
    return out


def read_shard_retrying(name: str, shard: int, read) -> list[Triplet]:
    """read() -> triplets, retried on network errors (a failed shard keeps nothing)."""
    for attempt in range(3):
        try:
            return read()
        except Exception as e:  # noqa: BLE001 - network hiccup: retry the shard
            log(f"WARNING: {name} shard {shard} attempt {attempt + 1}: {type(e).__name__}: {e}")
            time.sleep(5 * (attempt + 1))
    log(f"WARNING: {name} shard {shard} failed 3 times; skipped")
    return []


def stream_shards(name: str, n: int, n_shards: int, first: int, workers: int, read_shard) -> tuple[list[Triplet], list[int]]:
    """Read shards first, first+1, ... (up to `workers` at a time) until their contiguous prefix holds >= n
    triplets. read_shard(shard, limit, stop_event) -> triplets. Returns (triplets in shard order, shards used)."""
    stop = threading.Event()
    results: dict[int, list[Triplet]] = {}
    nxt, t0 = first, time.time()
    with ThreadPoolExecutor(workers) as pool:
        running = {}
        while True:
            have, s = 0, first  # triplets in the contiguous prefix of finished shards
            while s in results:
                have += len(results[s])
                s += 1
            if have >= n:
                break
            got = sum(map(len, results.values()))
            est = got / len(results) if results else None  # triplets per shard, known after the first shard

            def want_more():
                return not running if est is None else got + len(running) * est < n
            while len(running) < workers and nxt < n_shards and want_more():
                running[pool.submit(read_shard, nxt, n, stop)] = nxt
                nxt += 1
            if not running:
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in done:
                results[running.pop(fut)] = fut.result()
            got = sum(map(len, results.values()))
            log(f"{name}: {len(results)} shards read, {got} triplets, {got / (time.time() - t0):.0f}/s")
        stop.set()
    order = sorted(results)
    return [t for s in order for t in results[s]], order


def mp_read_shard(shard: int, n_shards: int, limit: int, a, stop: threading.Event) -> list[Triplet]:
    import pyarrow as pa
    from huggingface_hub import HfFileSystem
    path = f"datasets/{MP_REPO}/data-{shard:05d}-of-{n_shards:05d}.arrow"

    def read():
        out, n_rows = [], 0
        with HfFileSystem().open(path, "rb", block_size=8 << 20) as f:
            for batch in pa.ipc.open_stream(f):
                rows = batch.to_pylist()
                out.extend(mp_rows_to_triplets(rows, shard, n_rows, a.seed, a.texts_per_pair, a.out_images))
                n_rows += len(rows)
                if len(out) >= limit or stop.is_set():
                    break
        return out
    return read_shard_retrying("megapairs", shard, read)


def fetch_megapairs(a) -> dict:
    from huggingface_hub import HfFileSystem
    n = a.max_triplets or 200_000
    n_shards = sum(p.endswith(".arrow") for p in HfFileSystem().ls(f"datasets/{MP_REPO}", detail=False))
    raw, used = stream_shards("megapairs", n, n_shards, a.first_shard, a.workers,
                              lambda sh, lim, stop: mp_read_shard(sh, n_shards, lim, a, stop))
    trip, drop = dedupe(raw)
    trip = trip[:n]
    keys = {k for t in trip for k in (t.ref, t.target)}
    locations = {k: mp_rel(k) for k in sorted(keys) if (a.out_images / mp_rel(k)).exists()}
    return write_set("megapairs", trip, locations, a.out_csv, {
        "source": f"hf://datasets/{MP_REPO} (ungated repack of the gated JUNJIE99/MegaPairs)", "n_raw": len(raw),
        "dedupe": drop, "shards": used, "texts_per_pair": a.texts_per_pair,
        "license": "MegaPairs CC-BY-4.0 (HF tag; annotations MIT per BGE-VL cards), original gated for research "
                   "use; repack tagged Apache-2.0"})


# ----------------------------------------------------------------------------- UltraEdit (editing triplets)

UE_STYLE_WORDS = ("painting", "paint ", "sketch", "cartoon", "watercolor", "watercolour", "style", "drawing",
                  "anime", "pixel art", "oil ", "illustration", "comic", "van gogh", "impressionis", "pencil")


def ue_keep(row: dict, min_dir: float, min_img: float, max_img: float, keep_style: bool) -> bool:
    """Quality filter: a real edit (CLIP direction), the scene kept (image similarity), no style transfer."""
    if (row.get("clip_sim_dir") or 0) < min_dir:
        return False
    ci = row.get("clip_sim_image") or 0
    if not (min_img <= ci <= max_img):
        return False
    text = (row.get("edit_prompt") or "").lower()
    return keep_style or not any(w in text for w in UE_STYLE_WORDS)


def ue_rel(key: str) -> str:
    return f"ultraedit/{key[:3]}/{key}.jpg"


def ue_rows_to_triplets(rows: list[dict], a, out_images: Path) -> list[Triplet]:
    import hashlib
    out = []
    for x in rows:
        si, ei = x.get("source_image") or {}, x.get("edited_image") or {}
        if not si.get("bytes") or not ei.get("bytes") or not ue_keep(x, a.ue_min_dir, a.ue_min_img_sim,
                                                                    a.ue_max_img_sim, a.ue_keep_style):
            continue
        ref = "s" + hashlib.sha1(si["bytes"]).hexdigest()[:16]  # identical source images share one id
        tgt = "e" + (Path(ei.get("path") or "").stem or hashlib.sha1(ei["bytes"]).hexdigest()[:16])
        for k, im in ((ref, si), (tgt, ei)):
            dest = out_images / ue_rel(k)
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + f".part{threading.get_ident()}")
                tmp.write_bytes(im["bytes"])
                os.replace(tmp, dest)
        out.append(Triplet(ref, x["edit_prompt"], tgt))
    return out


def ue_read_shard(path: str, shard: int, limit: int, a, stop: threading.Event) -> list[Triplet]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    cols = ["edit_prompt", "clip_sim_dir", "clip_sim_image", "source_image", "edited_image"]

    def read():
        out = []
        with HfFileSystem().open(path, "rb", block_size=8 << 20) as f:
            pf = pq.ParquetFile(f)
            for g in range(pf.metadata.num_row_groups):
                out.extend(ue_rows_to_triplets(pf.read_row_group(g, columns=cols).to_pylist(), a, a.out_images))
                if len(out) >= limit or stop.is_set():
                    break
        return out
    return read_shard_retrying("ultraedit", shard, read)


def fetch_ultraedit(a) -> dict:
    from huggingface_hub import HfFileSystem
    n = a.max_triplets or 100_000
    files = sorted(p for p in HfFileSystem().ls(f"datasets/{UE_REPO}/data", detail=False) if p.endswith(".parquet"))
    raw, used = stream_shards("ultraedit", n, len(files), a.first_shard, a.workers,
                              lambda sh, lim, stop: ue_read_shard(files[sh], sh, lim, a, stop))
    trip, drop = dedupe(raw)
    trip = trip[:n]
    keys = {k for t in trip for k in (t.ref, t.target)}
    locations = {k: ue_rel(k) for k in sorted(keys) if (a.out_images / ue_rel(k)).exists()}
    return write_set("ultraedit", trip, locations, a.out_csv, {
        "source": f"hf://datasets/{UE_REPO}", "n_raw_kept_by_filter": len(raw), "dedupe": drop, "shards": used,
        "filter": {"clip_sim_dir_min": a.ue_min_dir, "clip_sim_image": [a.ue_min_img_sim, a.ue_max_img_sim],
                   "style_prompts_dropped": not a.ue_keep_style},
        "license": "UltraEdit CC-BY-4.0; source images from public datasets (COCO etc.), edits generated"})


FETCHERS = {"fiq": fetch_fiq, "lasco": fetch_lasco, "megapairs": fetch_megapairs,
            "ultraedit": fetch_ultraedit}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(FETCHERS))
    ap.add_argument("--out-images", required=True, help="images root; files go to <root>/<dataset>/...")
    ap.add_argument("--max-triplets", type=int, default=None,
                    help="keep at most N triplets (fiq/lasco: seeded random subset; megapairs: first N, default "
                         "200000; ultraedit: first N that pass the filter, default 100000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16, help="download threads (megapairs: shards in parallel)")
    ap.add_argument("--out-csv", default=None, help="CSV folder (default data/extra/<dataset>)")
    ap.add_argument("--download-dir", default=None, help="archives/annotations (default <out-images>/_downloads)")
    ap.add_argument("--source", default=None, help="local copy of the archive/annotation (fiq zip, lasco json)")
    ap.add_argument("--stream", action="store_true", help="fiq: read only the needed zip members over HTTP")
    ap.add_argument("--fiq-splits", default="train", help="fiq: comma list of FashionIQ splits (train,val)")
    ap.add_argument("--image-mode", default="auto", choices=["auto", "files", "zip"], help="lasco: COCO source")
    ap.add_argument("--coco-zip", default=None, help="lasco: local train2014.zip")
    ap.add_argument("--first-shard", type=int, default=0, help="megapairs/ultraedit: first shard to stream")
    ap.add_argument("--texts-per-pair", type=int, default=1, help="megapairs: query texts kept per pair")
    ap.add_argument("--ue-min-dir", type=float, default=0.38, help="ultraedit: min CLIP edit-direction similarity")
    ap.add_argument("--ue-min-img-sim", type=float, default=0.75, help="ultraedit: min CLIP source-edit similarity")
    ap.add_argument("--ue-max-img-sim", type=float, default=0.98, help="ultraedit: max CLIP source-edit similarity")
    ap.add_argument("--ue-keep-style", action="store_true", help="ultraedit: keep style-transfer prompts")
    a = ap.parse_args(argv)
    a.out_images = Path(a.out_images)
    a.out_csv = Path(a.out_csv) if a.out_csv else EXTRA / a.dataset
    a.download_dir = Path(a.download_dir) if a.download_dir else a.out_images / "_downloads"
    t0 = time.time()
    stats = FETCHERS[a.dataset](a)
    log(f"done in {time.time() - t0:.0f}s")
    return stats


if __name__ == "__main__":
    main()
