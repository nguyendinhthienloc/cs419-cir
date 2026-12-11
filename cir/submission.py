"""Submission writer and validator.

csv (default, mirrors data/codabench/train-data/gt.csv):
    query_index,retrieved_image_id
    cirr:val:q:12060,cirr:img:dev-1028-1-img1      <- rank 1
    cirr:val:q:12060,cirr:img:dev-430-3-img0       <- rank 2
    ...
cirr_json: official CIRR test-server format
    {"version": "rc2", "metric": "recall", "<pairid>": ["dev-1028-1-img1", ...], ...}
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

from cir.data import IMG_PREFIX

HEADER = ["query_index", "retrieved_image_id"]
MAX_K = 50


def _dedupe(ids: Iterable[str]) -> list[str]:
    seen, out = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def _pairid(qid: str) -> str:
    return qid.rsplit(":", 1)[-1]


def _strip(img_id: str) -> str:
    return img_id[len(IMG_PREFIX):] if img_id.startswith(IMG_PREFIX) else img_id


def write_submission(ranked: dict[str, list[str]], path: str | Path, fmt: str = "csv", k: int = 50) -> Path:
    """Write the top-k (deduplicated, rank order) per query. k is clamped to 1..50."""
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k must be in [1, {MAX_K}], got {k}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "csv":
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            for qid, ids in ranked.items():
                for img in _dedupe(ids)[:k]:
                    w.writerow([qid, img])
    elif fmt == "cirr_json":
        out: dict[str, object] = {"version": "rc2", "metric": "recall"}
        for qid, ids in ranked.items():
            out[_pairid(qid)] = [_strip(i) for i in _dedupe(ids)[:k]]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f)
    else:
        raise ValueError(f"unknown submission format {fmt!r} (csv | cirr_json)")
    return path


def read_submission(path: str | Path) -> dict[str, list[str]]:
    """Read either format back into {qid-or-pairid: [image ids]} (rank order, duplicates kept)."""
    path = Path(path)
    if path.suffix == ".json":
        data = json.load(open(path, encoding="utf-8"))
        return {str(q): list(v) for q, v in data.items() if q not in ("version", "metric")}
    out: dict[str, list[str]] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["query_index"], []).append(r["retrieved_image_id"])
    return out


def validate_submission(path: str | Path, queries, image_ids: Iterable[str], k: int = 50) -> list[str]:
    """Return the problems found ([] = OK).

    queries: list of cir.data.Query (qid, ref_ids). image_ids: corpus image ids (with the cirr:img: prefix).
    Checks: header (csv), every query present and no unknown query, 1 <= K <= k (k <= 50),
    ids exist in the corpus, no duplicate ids per query, no reference image returned.
    """
    path = Path(path)
    problems: list[str] = []
    k = min(k, MAX_K)
    is_json = path.suffix == ".json"
    if not path.exists():
        return [f"{path} does not exist"]
    if not is_json:
        with open(path, encoding="utf-8", newline="") as f:
            header = next(csv.reader(f), None)
        if header != HEADER:
            problems.append(f"bad header {header!r}, expected {HEADER!r}")
            return problems
    else:
        raw = json.load(open(path, encoding="utf-8"))
        if raw.get("version") != "rc2" or raw.get("metric") not in ("recall", "recall_subset"):
            problems.append("cirr_json must carry version='rc2' and metric='recall'|'recall_subset'")

    sub = read_submission(path)
    corpus = set(image_ids)
    if is_json:  # json uses bare pairids and bare image names
        corpus = {_strip(i) for i in corpus}
        key = lambda q: _pairid(q.qid)  # noqa: E731
        refs_of = lambda q: {_strip(r) for r in q.ref_ids}  # noqa: E731
    else:
        key = lambda q: q.qid  # noqa: E731
        refs_of = lambda q: set(q.ref_ids)  # noqa: E731

    expected = {key(q): q for q in queries}
    missing = [q for q in expected if q not in sub]
    if missing:
        problems.append(f"{len(missing)} queries missing, e.g. {missing[:3]}")
    unknown = [q for q in sub if q not in expected]
    if unknown:
        problems.append(f"{len(unknown)} unknown queries, e.g. {unknown[:3]}")

    for qk, ids in sub.items():
        if not 1 <= len(ids) <= k:
            problems.append(f"{qk}: K={len(ids)} outside [1, {k}]")
        if len(set(ids)) != len(ids):
            problems.append(f"{qk}: duplicate image ids")
        bad = [i for i in ids if i not in corpus]
        if bad:
            problems.append(f"{qk}: {len(bad)} ids not in corpus, e.g. {bad[:2]}")
        q = expected.get(qk)
        if q is not None:
            hit = refs_of(q) & set(ids)
            if hit:
                problems.append(f"{qk}: returns its reference image(s) {sorted(hit)}")
    return problems
