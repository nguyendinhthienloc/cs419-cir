"""Download the CIRR *train* images (NLVR2 originals) from the HF parquet mirror `pingzhili/nlvr2` and lay them
out under OUT/<location from data/codabench/train-data/images.csv> (e.g. OUT/train/34/train-11041-0-img1.png).

The per-file M-BEIR mirror hit HF 429 rate limits (103K files), so we use the 38-shard parquet repack instead
(identifier like train-10171-0-0 -> images base-img0 / base-img1). Shards are deleted after extraction.

  python scripts/fetch_cirr_train.py --out /content/cirr_train --tmp /content/nlvr2
"""
import argparse
import csv
import glob
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/content/cirr_train")
    ap.add_argument("--tmp", default="/content/nlvr2")
    ap.add_argument("--images-csv", default=str(REPO / "data/codabench/train-data/images.csv"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from huggingface_hub import snapshot_download
    import pyarrow.parquet as pq

    t = time.time()
    loc = {r["image_id"].split(":")[-1]: r["location"]
           for r in csv.DictReader(open(a.images_csv, encoding="utf-8"))}
    print("need", len(loc), flush=True)
    snapshot_download("pingzhili/nlvr2", repo_type="dataset", allow_patterns=["data/train-*.parquet"],
                      local_dir=a.tmp, max_workers=a.workers)
    print("downloaded", round(time.time() - t), "s", flush=True)
    got = 0
    for f in sorted(glob.glob(os.path.join(a.tmp, "data", "train-*.parquet"))):
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=256, columns=["identifier", "image0", "image1"]):
            cols = [b.column(c).to_pylist() for c in ("identifier", "image0", "image1")]
            for ident, i0, i1 in zip(*cols):
                base = ident.rsplit("-", 1)[0]
                for k, im in ((0, i0), (1, i1)):
                    name = f"{base}-img{k}"
                    if name in loc and im and im.get("bytes"):
                        p = os.path.join(a.out, loc[name])
                        if not os.path.exists(p):
                            os.makedirs(os.path.dirname(p), exist_ok=True)
                            with open(p, "wb") as fh:
                                fh.write(im["bytes"])
                            got += 1
        os.remove(f)
    have = sum(os.path.exists(os.path.join(a.out, v)) for v in loc.values())
    print("NLVR2_DONE extracted", got, "have", have, "of", len(loc), "seconds", round(time.time() - t), flush=True)
    return 0 if have == len(loc) else 1


if __name__ == "__main__":
    sys.exit(main())
