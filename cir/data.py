"""Data layer: Codabench CSVs, ground truth, and an image store.

ID conventions (from the Codabench files):
  query id   -> "cirr:val:q:12060"
  image id   -> "cirr:img:dev-244-0-img0"
"""
from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from PIL import Image

IMG_PREFIX = "cirr:img:"
VAL_Q_PREFIX = "cirr:val:q:"


@dataclass
class Query:
    qid: str
    text: str
    ref_ids: list[str] = field(default_factory=list)  # 1 or 2 reference images


def _read_csv(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:  # tolerate a BOM
        return [r for r in csv.DictReader(f) if any((v or "").strip() for v in r.values())]


def _clean(v) -> str:
    v = (v or "").strip()
    return "" if v.lower() in {"", "nan", "none", "null"} else v


def load_queries(path: str | Path) -> list[Query]:
    out = []
    for r in _read_csv(path):
        # any column named reference_image_id, reference_image_id_2, _3, ... (PinPoint has multi-image queries)
        ref_cols = sorted((c for c in r if c and c.startswith("reference_image_id")),
                          key=lambda c: (len(c), c))
        refs = [x for x in (_clean(r[c]) for c in ref_cols) if x]
        out.append(Query(r["input_id"].strip(), r["instruction"].strip(), refs))
    return out


def load_image_index(path: str | Path) -> list[tuple[str, str]]:
    """Return [(image_id, relative_location)] in file order."""
    seen, out = set(), []
    for r in _read_csv(path):
        i = r["image_id"].strip()
        if i not in seen:
            seen.add(i)
            out.append((i, r["location"].strip()))
    return out


def load_gt(path: str | Path) -> dict[str, list[str]]:
    """gt.csv -> {query_id: [positive image ids]} (multiple rows per query allowed)."""
    gt: dict[str, list[str]] = {}
    for r in _read_csv(path):
        q, i = r["query_index"].strip(), r["retrieved_image_id"].strip()
        if i not in gt.setdefault(q, []):
            gt[q].append(i)
    return gt


def load_cirr_official(path: str | Path, split_prefix: str = VAL_Q_PREFIX):
    """Official CIRR cap.rc2.<split>.json -> (gt, subsets).

    gt:      {qid: [target image id]}
    subsets: {qid: [image ids in the query's img_set, reference removed]}  (Recall_subset)
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    gt, subsets = {}, {}
    for x in data:
        qid = f"{split_prefix}{x['pairid']}"
        if "target_hard" in x:
            gt[qid] = [IMG_PREFIX + x["target_hard"]]
        members = [IMG_PREFIX + m for m in x["img_set"]["members"] if m != x["reference"]]
        subsets[qid] = members
    return gt, subsets


def local_path(location: str) -> str:
    """Codabench `location` -> path under the image root. Local paths pass through; a URL (PinPoint:
    https://i.pinimg.com/736x/af/d9/de/<hash>.jpg) maps to its URL path (736x/af/d9/de/<hash>.jpg),
    which is where scripts/fetch_pinpoint.py saves it."""
    if "://" in location:
        location = location.split("://", 1)[1].split("/", 1)[1].split("?", 1)[0]
    return location.lstrip("/")


class ImageStore:
    """image_id -> PIL.Image. Backed by a folder (Codabench `location`) or HF parquet shards."""

    def __init__(self, ids: list[str], loader):
        self.ids = ids
        self._loader = loader

    def __len__(self):
        return len(self.ids)

    def get(self, image_id: str) -> Image.Image:
        with self._loader(image_id) as im:  # close file handles (110K-image corpora)
            return im.convert("RGB")

    @classmethod
    def from_folder(cls, root: str | Path, images_csv: str | Path) -> "ImageStore":
        root = Path(root)
        index = dict(load_image_index(images_csv))
        missing: list[str] = []

        def load(i: str) -> Image.Image:
            try:
                return Image.open(root / local_path(index[i]))
            except FileNotFoundError:
                # PinPoint: a few gallery URLs are gone (HTTP 403). Keep the id in the corpus with a flat gray
                # image, which ranks near the bottom, instead of crashing a 110K-image encode.
                if i not in missing:
                    missing.append(i)
                    print(f"[ImageStore] missing image {i} -> gray placeholder ({len(missing)} so far)", flush=True)
                return Image.new("RGB", (224, 224), (128, 128, 128))

        store = cls(list(index), load)
        store.missing = missing
        return store

    @classmethod
    def from_parquet(cls, parquet_files: Iterable[str | Path], images_csv: str | Path,
                     id_col: str = "id", img_col: str = "img") -> "ImageStore":
        """Load images held as bytes in parquet (e.g. HF royokong/cirr_imgs). Keeps encoded bytes in RAM."""
        import pyarrow.parquet as pq

        wanted = [i for i, _ in load_image_index(images_csv)]
        wanted_set = set(wanted)
        blobs: dict[str, bytes] = {}
        for f in parquet_files:  # stream record batches; keep only images listed in images_csv
            for batch in pq.ParquetFile(f).iter_batches(batch_size=256, columns=[id_col, img_col]):
                for rid, img in zip(batch.column(id_col).to_pylist(), batch.column(img_col).to_pylist()):
                    key = rid if rid.startswith(IMG_PREFIX) else IMG_PREFIX + rid
                    if key in wanted_set:
                        blobs[key] = img["bytes"] if isinstance(img, dict) else img
        missing = [i for i in wanted if i not in blobs]
        if missing:
            raise KeyError(f"{len(missing)} images missing from parquet, e.g. {missing[:3]}")
        return cls(wanted, lambda i: Image.open(io.BytesIO(blobs[i])))
