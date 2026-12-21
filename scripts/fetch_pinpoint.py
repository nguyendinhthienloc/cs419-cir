"""Download the PinPoint (private split) images listed by URL in data/codabench/private-inputs/images.csv.

Each image is saved under --root at its URL path (cir.data.local_path), e.g.
  https://i.pinimg.com/736x/af/d9/de/<hash>.jpg -> <root>/736x/af/d9/de/<hash>.jpg
which is where ImageStore.from_folder looks. Re-running skips files already on disk, so an interrupted run resumes.

  python scripts/fetch_pinpoint.py                        # all 109,600 images, 64 threads, into $CIR_ROOT/data/images
  python scripts/fetch_pinpoint.py --limit 50             # smoke test
  python scripts/fetch_pinpoint.py --zip /content/drive/MyDrive/cs419-cir/data/pinpoint_images.zip

--zip writes the downloaded tree (stored, not re-compressed: JPEGs) so a fresh runtime can unzip it into --root.
Failures go to <root>/pinpoint_failed.txt; the script exits non-zero if any image is still missing.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cir.config import CODABENCH, DATA  # noqa: E402
from cir.data import load_image_index, local_path  # noqa: E402

UA = "Mozilla/5.0 (compatible; cs419-cir-fetch/1.0)"


def fetch(url: str, dest: Path, retries: int, timeout: float) -> str | None:
    """Download url to dest (atomic). None on success, else the last error."""
    if dest.exists() and dest.stat().st_size > 0:
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    err = "unknown"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=timeout) as r:
                data = r.read()
            if not data or data[:2] != b"\xff\xd8":  # JPEG magic; pinimg serves only .jpg here
                raise ValueError(f"not a JPEG ({len(data)} bytes)")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return None
        except Exception as e:  # noqa: BLE001  (network errors vary: HTTPError, URLError, timeout, ...)
            err = f"{type(e).__name__}: {e}"
            if getattr(e, "code", None) == 404:
                break
            time.sleep(min(2 ** attempt, 30))
    return err


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images-csv", default=str(CODABENCH / "private-inputs" / "images.csv"))
    ap.add_argument("--root", default=str(DATA / "images"))
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=30)
    ap.add_argument("--limit", type=int, default=None, help="first N images only (smoke test)")
    ap.add_argument("--zip", default=None, help="after downloading, write the image tree to this zip")
    a = ap.parse_args(argv)

    root = Path(a.root)
    items = [(i, loc) for i, loc in load_image_index(a.images_csv) if "://" in loc]
    if a.limit:
        items = items[: a.limit]
    print(f"{len(items)} images -> {root} ({a.threads} threads)", flush=True)

    failed, t0, done = {}, time.time(), 0
    with cf.ThreadPoolExecutor(a.threads) as ex:
        futs = {ex.submit(fetch, loc, root / local_path(loc), a.retries, a.timeout): (i, loc) for i, loc in items}
        for f in cf.as_completed(futs):
            done += 1
            err = f.result()
            if err:
                failed[futs[f]] = err
            if done % 5000 == 0 or done == len(items):
                dt = time.time() - t0
                print(f"  {done}/{len(items)}  failed {len(failed)}  {done / dt:.0f} img/s  {dt / 60:.1f} min", flush=True)

    fail_file = root / "pinpoint_failed.txt"
    if failed:
        fail_file.write_text("".join(f"{i}\t{loc}\t{e}\n" for (i, loc), e in failed.items()), encoding="utf-8")
        print(f"{len(failed)} failed -> {fail_file} (re-run to retry)")
    elif fail_file.exists():
        fail_file.unlink()

    if a.zip:
        z = Path(a.zip)
        z.parent.mkdir(parents=True, exist_ok=True)
        tmp = z.with_name(z.name + ".part")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zf:
            for _, loc in items:
                p = root / local_path(loc)
                if p.exists():
                    zf.write(p, local_path(loc))
        tmp.replace(z)
        print(f"zipped -> {z} ({z.stat().st_size / 1e9:.2f} GB)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
