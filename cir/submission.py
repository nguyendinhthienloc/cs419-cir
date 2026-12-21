"""Submission writer and validator.

codabench (default; the CS419 Codabench spec, from the project slides): UTF-8 submission.csv,
    header `input_id,image_ids`, one row per query, image_ids = a JSON list of 0-50 gallery ids,
    best first ([] = empty ranking). Uploaded as a ZIP with submission.csv at its root (written alongside).
    input_id,image_ids
    cirr:val:q:12060,"[""cirr:img:dev-1028-1-img1"", ""cirr:img:dev-430-3-img0"", ...]"

csv (legacy, mirrors data/codabench/train-data/gt.csv):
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
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from cir.data import IMG_PREFIX

HEADER = ["query_index", "retrieved_image_id"]
CODABENCH_HEADER = ["input_id", "image_ids"]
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


def submission_zip_name(split: str, run: str, when: datetime | None = None, commit: str | None = None) -> str:
    """Versioned Codabench zip name: submission_<split>_<run>_<UTC yyyymmdd-HHMM>_<commit>.zip.
    Codabench accepts any zip name; only submission.csv at the zip root matters."""
    from cir._version import code_version
    when = when or datetime.now(timezone.utc)
    slug = re.sub(r"[^A-Za-z0-9.-]+", "-", run).strip("-")
    if slug.startswith(f"{split}-"):  # run "private-s01-sub10" -> submission_private_s01-sub10_...
        slug = slug[len(split) + 1:]
    return f"submission_{split}_{slug}_{when:%Y%m%d-%H%M}_{commit or code_version()}.zip"


def write_submission(ranked: dict[str, list[str]], path: str | Path, fmt: str = "codabench", k: int = 50,
                     zip_name: str | None = None, manifest: dict | None = None) -> Path:
    """Write the top-k (deduplicated, rank order) per query. k must be in 1..50.
    fmt=codabench also writes <path dir>/<zip_name> (default submission.zip; see submission_zip_name) containing
    the csv as submission.csv, and, if manifest is given, <zip stem>.json next to it (what produced the file)."""
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k must be in [1, {MAX_K}], got {k}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "codabench":
        import zipfile
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(CODABENCH_HEADER)
            for qid, ids in ranked.items():
                w.writerow([qid, json.dumps(_dedupe(ids)[:k])])
        zp = path.parent / (zip_name or "submission.zip")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(path, "submission.csv")
        if manifest is not None:
            from cir._version import code_version
            meta = {"zip": zp.name, "commit": code_version(), "written_utc": datetime.now(timezone.utc).isoformat(),
                    "n_queries": len(ranked), "k": k, **manifest}
            zp.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    elif fmt == "csv":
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
        raise ValueError(f"unknown submission format {fmt!r} (codabench | csv | cirr_json)")
    return path


def _is_json(path: Path) -> bool:
    return path.suffix.lower() == ".json"


def read_submission(path: str | Path) -> dict[str, list[str]]:
    """Read either format back into {qid-or-pairid: [image ids]} (rank order, duplicates kept).
    Malformed csv rows (not exactly 2 fields) and non-list json values are skipped; validate_submission reports them."""
    path = Path(path)
    if _is_json(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        return {str(q): list(v) for q, v in data.items()
                if q not in ("version", "metric") and isinstance(v, list)}
    out: dict[str, list[str]] = {}
    with open(path, encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        header = next(rows, None)
        if header == CODABENCH_HEADER:
            for r in rows:
                if len(r) == 2:
                    try:
                        v = json.loads(r[1])
                    except json.JSONDecodeError:
                        continue
                    if isinstance(v, list):
                        out[r[0]] = [str(x) for x in v]
            return out
        for r in rows:
            if len(r) == 2:
                out.setdefault(r[0], []).append(r[1])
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
    is_json = _is_json(path)
    if not path.exists():
        return [f"{path} does not exist"]
    if not is_json:
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        header = rows[0] if rows else None
        if header not in (HEADER, CODABENCH_HEADER):
            problems.append(f"bad header {header!r}, expected {CODABENCH_HEADER!r} or {HEADER!r}")
            return problems
        bad_rows = [n for n, r in enumerate(rows[1:], start=2) if len(r) != 2 or not all(x.strip() for x in r)]
        if header == CODABENCH_HEADER:
            def _bad_list(x):
                try:
                    v = json.loads(x)
                except json.JSONDecodeError:
                    return True
                return not (isinstance(v, list) and all(isinstance(i, str) for i in v))
            bad_rows += [n for n, r in enumerate(rows[1:], start=2) if len(r) == 2 and _bad_list(r[1])]
        if bad_rows:
            problems.append(f"{len(bad_rows)} malformed csv rows (blank, empty field or not 2 columns), "
                            f"e.g. line {bad_rows[0]}")
    else:
        try:
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
        except json.JSONDecodeError as e:
            return [f"invalid json: {e}"]
        if not isinstance(raw, dict):
            return ["cirr_json must be a json object"]
        if raw.get("version") != "rc2" or raw.get("metric") not in ("recall", "recall_subset"):
            problems.append("cirr_json must carry version='rc2' and metric='recall'|'recall_subset'")
        bad = [q for q, v in raw.items() if q not in ("version", "metric")
               and not (isinstance(v, list) and all(isinstance(x, str) for x in v))]
        if bad:
            problems.append(f"{len(bad)} json values are not lists of strings, e.g. {bad[:3]}")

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
