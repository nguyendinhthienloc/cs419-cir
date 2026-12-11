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
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_queries(path: str | Path) -> list[Query]:
    out = []
    for r in _read_csv(path):
        refs = [r["reference_image_id"]]
        if r.get("reference_image_id_2"):
            refs.append(r["reference_image_id_2"])
        out.append(Query(r["input_id"], r["instruction"], refs))
    return out


def load_image_index(path: str | Path) -> list[tuple[str, str]]:
    """Return [(image_id, relative_location)] in file order."""
    return [(r["image_id"], r["location"]) for r in _read_csv(path)]


def load_gt(path: str | Path) -> dict[str, list[str]]:
    """gt.csv -> {query_id: [positive image ids]} (multiple rows per query allowed)."""
    gt: dict[str, list[str]] = {}
    for r in _read_csv(path):
        gt.setdefault(r["query_index"], []).append(r["retrieved_image_id"])
    return gt


def load_cirr_official(path: str | Path, split_prefix: str = VAL_Q_PREFIX):
    """Official CIRR cap.rc2.<split>.json -> (gt, subsets).

    gt:      {qid: [target image id]}
    subsets: {qid: [image ids in the query's img_set, reference removed]}  (Recall_subset)
    """
    data = json.load(open(path, encoding="utf-8"))
    gt, subsets = {}, {}
    for x in data:
        qid = f"{split_prefix}{x['pairid']}"
        if "target_hard" in x:
            gt[qid] = [IMG_PREFIX + x["target_hard"]]
        members = [IMG_PREFIX + m for m in x["img_set"]["members"] if m != x["reference"]]
        subsets[qid] = members
    return gt, subsets


class ImageStore:
    """image_id -> PIL.Image. Backed by a folder (Codabench `location`) or HF parquet shards."""

    def __init__(self, ids: list[str], loader):
        self.ids = ids
        self._loader = loader

    def __len__(self):
        return len(self.ids)

    def get(self, image_id: str) -> Image.Image:
        return self._loader(image_id).convert("RGB")

    @classmethod
    def from_folder(cls, root: str | Path, images_csv: str | Path) -> "ImageStore":
        root = Path(root)
        index = dict(load_image_index(images_csv))
        return cls(list(index), lambda i: Image.open(root / index[i]))

    @classmethod
    def from_parquet(cls, parquet_files: Iterable[str | Path], images_csv: str | Path,
                     id_col: str = "id", img_col: str = "img") -> "ImageStore":
        """Load images held as bytes in parquet (e.g. HF royokong/cirr_imgs). Keeps encoded bytes in RAM."""
        import pyarrow.parquet as pq

        wanted = [i for i, _ in load_image_index(images_csv)]
        blobs: dict[str, bytes] = {}
        for f in parquet_files:
            t = pq.read_table(f, columns=[id_col, img_col]).to_pylist()
            for row in t:
                blobs[IMG_PREFIX + row[id_col]] = row[img_col]["bytes"]
        missing = [i for i in wanted if i not in blobs]
        if missing:
            raise KeyError(f"{len(missing)} images missing from parquet, e.g. {missing[:3]}")
        return cls(wanted, lambda i: Image.open(io.BytesIO(blobs[i])))
