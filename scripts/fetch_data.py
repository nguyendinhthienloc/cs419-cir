"""Download the public CIRR val images and official val answers into $CIR_ROOT/data.

- HF dataset royokong/cirr_imgs, val parquet shards  -> $CIR_ROOT/data/hf/cirr_imgs/data/val-*.parquet
- official CIRR cap.rc2.val.json                       -> $CIR_ROOT/data/cirr_official/cap.rc2.val.json

Idempotent: files already present are skipped (use --force to re-download).

    python scripts/fetch_data.py [--splits val] [--force]
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cir.config import DATA  # noqa: E402

HF_REPO = "royokong/cirr_imgs"
CIRR_URL = "https://raw.githubusercontent.com/Cuberick-Orion/CIRR/cirr_dataset/captions/cap.rc2.{split}.json"


def fetch_parquet(splits: list[str], force: bool = False) -> Path:
    """snapshot_download is resumable and skips complete files, so it is always called: an interrupted
    multi-shard download is completed, and --force re-downloads."""
    out = DATA / "hf" / "cirr_imgs"
    from huggingface_hub import snapshot_download

    have = sorted((out / "data").glob("*.parquet"))
    print(f"[fetch] syncing {HF_REPO} {splits} -> {out} ({len(have)} shards present)")
    try:
        snapshot_download(repo_id=HF_REPO, repo_type="dataset", local_dir=str(out),
                          allow_patterns=[f"data/{s}-*.parquet" for s in splits], force_download=force)
    except Exception as e:  # noqa: BLE001 - offline with shards present: keep going
        if have and not force:
            print(f"[fetch] warning: could not reach the Hub ({type(e).__name__}); using the local shards")
        else:
            raise
    for f in sorted((out / "data").glob("*.parquet")):
        print(f"[fetch]   {f.name}  {f.stat().st_size / 1e6:.1f} MB")
    return out


def fetch_cirr_json(splits: list[str], force: bool = False) -> list[Path]:
    out_dir = DATA / "cirr_official"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for s in splits:
        dst = out_dir / f"cap.rc2.{s}.json"
        paths.append(dst)
        if dst.exists() and dst.stat().st_size > 0 and not force:
            print(f"[fetch] {dst} exists, skipping")
            continue
        url = CIRR_URL.format(split=s)
        print(f"[fetch] {url} -> {dst}")
        tmp = dst.with_suffix(".json.part")
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(dst)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default="val", help="comma-separated parquet/json splits (default: val)")
    ap.add_argument("--force", action="store_true", help="re-download even if files exist")
    ap.add_argument("--skip-images", action="store_true")
    a = ap.parse_args(argv)
    splits = [s.strip() for s in a.splits.split(",") if s.strip()]
    print(f"[fetch] CIR data root: {DATA}")
    if not a.skip_images:
        fetch_parquet(splits, a.force)
    fetch_cirr_json(splits, a.force)
    print("[fetch] done")


if __name__ == "__main__":
    main()
