r"""End-to-end CIR pipeline CLI.

    python scripts/run_pipeline.py --config configs/default.yaml \
        --stages index,querygen,retrieve,rerank,eval,submit [--limit N] [--run-name NAME] \
        [--override fusion.image_weight=0.2 vlm.model_id=Qwen/Qwen2-VL-2B-Instruct]

Stages (each loads earlier caches, so they can run in separate invocations):
  index     SigLIP image index of the corpus      -> cache/<retriever>/index_<split>.npz
  querygen  VLM target descriptions (resumable)   -> cache/<vlm>/descriptions_<split>_<vlmkey>.jsonl
  retrieve  description/ref/instruction embeddings, fused stage-1 top-k
                                                  -> cache/<vlm>+<retriever>/desc_emb_<split>_<vlmkey>.npy,
                                                     stage1_<split>_<vlmkey>_<fusion>.json
                                                     cache/<retriever>/ref_emb_<split>.npy, instr_emb_<split>.npy
  rerank    VLM yes/no re-rank of the stage-1 top rerank.top_k
                                                  -> cache/<vlm>/rerank_<split>_<rerankkey>.jsonl
  eval      metrics vs. ground truth (official val json or gt.csv), if any -> outputs/<run>/metrics.json
  submit    submission file + validation          -> outputs/<run>/submission.csv
  (<fusion> = tw<..>_iw<..>_inw<..>_k<..>[_cw<combiner.weight>_c<checkpoint sha1[:10]>] (suffix only when
   combiner.enabled; the trained Combiner adds combiner.weight * cos(Combiner(ref, instruction), img)),
   <vlmkey> = px<vlm.max_pixels>_tok<vlm.max_new_tokens>_<vlm.dtype>[_p<vlm.prompt_version>],
   <rerankkey> = px<rerank.max_pixels>_<vlm.dtype>[_p<rerank.prompt_version>];
   the _p<version> suffix is added only when the prompt version is not "v1", so v1 paths are unchanged)
Every invocation also writes outputs/<run>/{efficiency.json, config.json}. Memory is reported in GiB.
Models load only when a stage needs them; the VLM is loaded once and shared by querygen and rerank.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cir.config import CACHE, CODABENCH, DATA, IMAGE_ROOT, OUTPUTS, REPO, ROOT, load_config  # noqa: E402
from cir.data import load_cirr_official, load_gt, load_image_index, load_queries  # noqa: E402
from cir.metrics import evaluate, recall_subset_at_k  # noqa: E402
from cir.params import CAP, assert_budget, count_params  # noqa: E402

STAGES = ["index", "querygen", "retrieve", "rerank", "eval", "submit"]
SPLIT_DIRS = {"public": "public-inputs", "train": "train-data", "private": "private-inputs"}  # private = PinPoint (no gt)
HF_SPLITS = {"public": "val", "train": "train"}       # royokong/cirr_imgs parquet shard prefix
OFFICIAL_SPLITS = {"public": "val", "train": "train"}  # cap.rc2.<split>.json
RERANK_MAX_PIXELS = 200704                             # 256*28*28
GIB = 1024 ** 3


def log(msg: str):
    print(f"[run_pipeline] {msg}", flush=True)


def tag(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")


# ----------------------------------------------------------------------------- config

def apply_overrides(cfg: dict, items: list[str]) -> dict:
    """key.sub=value (value parsed as YAML: 0.2 -> float, true -> bool, else str)."""
    cfg = copy.deepcopy(cfg)
    for it in items:
        key, eq, val = it.partition("=")
        if not eq or not key:
            raise SystemExit(f"bad --override {it!r}, expected key=value")
        parts = key.strip().split(".")
        d = cfg
        for p in parts[:-1]:
            d = d.setdefault(p, {})
            if not isinstance(d, dict):
                raise SystemExit(f"--override {key}: {p} is not a section")
        if parts[-1] not in d:
            log(f"warning: --override adds new key {key}")
        d[parts[-1]] = yaml.safe_load(val)
    return cfg


# ----------------------------------------------------------------------------- file helpers

def read_json(path: Path, default=None):
    if not Path(path).exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj, indent: int | None = 1):
    """Atomic write (temp file + os.replace), safe on Google Drive."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # truncated last line of an interrupted run
                continue
    return rows


def read_descriptions(path: Path) -> dict[str, str]:
    return {r["qid"]: r["description"] for r in read_jsonl(path) if "qid" in r and "description" in r}


def read_rerank(path: Path, model_id: str | None = None) -> dict[str, dict[str, float]]:
    """Re-rank JSONL {"qid","cands","scores","model"} -> {qid: {cand: score}}, rows merged per candidate
    (cir.rerank appends partial rows when new candidates are scored). Malformed rows are skipped."""
    out: dict[str, dict[str, float]] = {}
    for r in read_jsonl(path):
        if not all(k in r for k in ("qid", "cands", "scores")) or len(r["cands"]) != len(r["scores"]):
            continue
        if model_id and r.get("model", model_id) != model_id:
            continue
        out.setdefault(r["qid"], {}).update(zip(r["cands"], map(float, r["scores"])))
    return out


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _sidecar(npy: Path) -> Path:
    return npy.with_suffix(".meta.json")


def load_emb(npy: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """npy [N, D] + sidecar {"qids": [...], "texts": [...]} -> ({qid: row}, {qid: text})."""
    if not npy.exists() or not _sidecar(npy).exists():
        return {}, {}
    emb = np.load(npy)
    meta = read_json(_sidecar(npy))
    qids, texts = meta["qids"], meta.get("texts") or [""] * len(meta["qids"])
    return {q: emb[i] for i, q in enumerate(qids)}, dict(zip(qids, texts))


def save_emb(npy: Path, rows: dict[str, np.ndarray], texts: dict[str, str]):
    npy.parent.mkdir(parents=True, exist_ok=True)
    qids = list(rows)
    tmp = npy.with_name(npy.stem + ".tmp.npy")
    np.save(tmp, np.stack([rows[q] for q in qids]).astype(np.float32))
    os.replace(tmp, npy)
    write_json(_sidecar(npy), {"qids": qids, "texts": [texts.get(q, "") for q in qids]}, indent=None)


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def load_corpus_index(path: Path, corpus_ids: list[str]) -> tuple[list[str], np.ndarray]:
    """Cached index restricted to (and ordered like) the split's corpus, so ids outside the corpus can
    never be retrieved."""
    from cir.index import load_index
    ids, emb = load_index(path)
    pos = {i: n for n, i in enumerate(ids)}
    missing = [i for i in corpus_ids if i not in pos]
    if missing:
        raise SystemExit(f"index {path} lacks {len(missing)} corpus images (e.g. {missing[:2]}): rebuild it")
    rows = [pos[i] for i in corpus_ids]
    return list(corpus_ids), np.asarray(emb[rows], np.float32)


def index_fingerprint(path: Path) -> str:
    st = Path(path).stat()
    return f"{st.st_size}-{st.st_mtime_ns}"


def ref_embeddings(queries, corpus_ids: list[str], corpus: np.ndarray) -> np.ndarray:
    """Mean of each query's reference image embeddings from the index, renormalised."""
    pos = {i: n for n, i in enumerate(corpus_ids)}
    out = np.zeros((len(queries), corpus.shape[1]), np.float32)
    for r, q in enumerate(queries):
        rows = [pos[i] for i in q.ref_ids if i in pos]
        if rows:
            out[r] = corpus[rows].astype(np.float32).mean(0)
    return l2n(out)


# ----------------------------------------------------------------------------- cache keys

def stage1_k(cfg: dict) -> int:
    return max(int(cfg["rerank"].get("top_k", 0)), int(cfg["output"].get("k", 50)))


def fusion_weights(cfg: dict) -> tuple[float, float, float]:
    """(text_weight, image_weight, instr_weight); YAML fusion.instruction_weight -> fuse_scores(instr_weight)."""
    f = cfg["fusion"]
    return (float(f.get("text_weight", 1.0)), float(f.get("image_weight", 0.0)),
            float(f.get("instruction_weight", 0.0)))


def fusion_key(cfg: dict) -> str:
    tw, iw, inw = fusion_weights(cfg)
    key = f"tw{tw:g}_iw{iw:g}_inw{inw:g}_k{stage1_k(cfg)}"
    cw, ck = combiner_settings(cfg)
    if cw:  # a new checkpoint (different bytes) gets a new stage-1 cache file
        key += f"_cw{cw:g}_c{file_hash(ck)}"
    return key


# ----------------------------------------------------------------------------- trained combiner head

def combiner_ckpt(cfg: dict) -> Path:
    """combiner.ckpt (relative paths are under $CIR_ROOT), else cache/combiner/<retriever>/combiner.pt."""
    ck = (cfg.get("combiner") or {}).get("ckpt")
    if ck:
        ck = Path(ck)
        return ck if ck.is_absolute() else ROOT / ck
    return CACHE / "combiner" / tag(cfg["retriever"]["model_id"]) / "combiner.pt"


def combiner_settings(cfg: dict) -> tuple[float, Path | None]:
    """(combiner.weight, checkpoint path), or (0.0, None) when the combiner is disabled or has weight 0."""
    c = cfg.get("combiner") or {}
    w = float(c.get("weight", 1.0)) if c.get("enabled", False) else 0.0
    return (w, combiner_ckpt(cfg)) if w else (0.0, None)


_HASHES: dict[tuple, str] = {}


def file_hash(path: Path) -> str:
    """sha1[:10] of a file's bytes ("missing" if absent); memoised on (path, size, mtime)."""
    path = Path(path)
    if not path.exists():
        return "missing"
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _HASHES:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        _HASHES[key] = h.hexdigest()[:10]
    return _HASHES[key]


def combiner_queries(ckpt: Path, R: np.ndarray, I: np.ndarray, device: str = "cpu", model=None) -> np.ndarray:
    """Unit-norm Combiner query embeddings [Q, D] from reference-image (R) and instruction (I) embeddings."""
    if model is None:
        if not Path(ckpt).exists():
            raise SystemExit(f"combiner.enabled but no checkpoint at {ckpt}: run scripts/train_combiner.py "
                             f"or set combiner.ckpt")
        from cir.combiner import Combiner
        model = Combiner.load(ckpt, device)
    return model.encode_queries(R, I)


def prompt_version(section: dict) -> str:
    return str(section.get("prompt_version", "v1") or "v1")


def _pv_suffix(pv: str) -> str:
    return "" if pv == "v1" else f"_p{pv}"  # v1 keeps the original cache paths


def vlm_key(cfg: dict) -> str:
    v = cfg["vlm"]
    return (f"px{int(v.get('max_pixels', 401408))}_tok{int(v.get('max_new_tokens', 64))}_{v.get('dtype', 'bfloat16')}"
            + _pv_suffix(prompt_version(v)))


def rerank_key(cfg: dict) -> str:
    return (f"px{int(cfg['rerank'].get('max_pixels', RERANK_MAX_PIXELS))}_{cfg['vlm'].get('dtype', 'bfloat16')}"
            + _pv_suffix(prompt_version(cfg["rerank"])))


class CachePaths:
    def __init__(self, cfg: dict, split: str):
        self.split = split
        self.vlm_id = cfg["vlm"]["model_id"]
        self.ret_id = cfg["retriever"]["model_id"]
        self.ret = CACHE / tag(self.ret_id)
        self.vlm = CACHE / tag(self.vlm_id)
        self.pair = CACHE / f"{tag(self.vlm_id)}+{tag(self.ret_id)}"
        vk = vlm_key(cfg)
        # retriever-only caches (index path is stable across VLM settings)
        self.index = self.ret / f"index_{split}.npz"
        self.index_stats = self.ret / f"index_{split}.stats.json"
        self.ref_emb = self.ret / f"ref_emb_{split}.npy"
        self.instr_emb = self.ret / f"instr_emb_{split}.npy"
        # VLM-generation caches, keyed by the settings that change the generated text
        self.descriptions = self.vlm / f"descriptions_{split}_{vk}.jsonl"
        self.desc_emb = self.pair / f"desc_emb_{split}_{vk}.npy"
        self.stage1 = self.pair / f"stage1_{split}_{vk}_{fusion_key(cfg)}.json"
        # re-rank scores depend on (query, candidate, image size, dtype), not on the fusion weights
        self.rerank = self.vlm / f"rerank_{split}_{rerank_key(cfg)}.jsonl"
        self.params = CACHE / "params.json"


# ----------------------------------------------------------------------------- stage-1 helpers

def load_stage1(path: Path) -> dict:
    s1 = read_json(path, None) or {}
    s1.setdefault("results", {})
    s1.setdefault("subset_rank", {})
    return s1


def stale_stage1(s1: dict, qids: list[str], descs: dict[str, str], index_fp: str | None) -> list[str]:
    """qids whose stage-1 entry is missing, or was computed from another index or description."""
    if index_fp is not None and s1.get("fingerprint", {}).get("index") != index_fp:
        return list(qids)
    res = s1["results"]
    return [q for q in qids if q not in res or q not in descs or res[q].get("desc") != text_hash(descs[q])]


def final_ranking(stage1: dict, rerank_scores: dict[str, dict[str, float]] | None, qids: list[str],
                  top_k: int, weight: float, combine=None) -> tuple[dict[str, list[str]], int]:
    """Stage-1 order, with the top_k re-sorted by combine(stage1, rerank, weight) when every one of
    them has a cached re-rank score. Ranks after top_k keep the stage-1 order. Returns (ranking, n_reranked)."""
    res = stage1["results"]
    out, n_rr = {}, 0
    for qid in qids:
        ids, sc = res[qid]["ids"], res[qid]["scores"]
        have = (rerank_scores or {}).get(qid, {})
        head = ids[:top_k]
        if head and top_k > 0 and all(c in have for c in head):
            kk = len(head)
            comb = combine(np.asarray([sc[:kk]], np.float64), np.asarray([[have[c] for c in head]], np.float64),
                           weight)[0]
            order = np.argsort(-np.asarray(comb), kind="stable")
            out[qid] = [head[i] for i in order] + ids[kk:]
            n_rr += 1
        else:
            out[qid] = list(ids)
    return out, n_rr


def subset_ranks(T: np.ndarray, R: np.ndarray, corpus: np.ndarray, corpus_ids: list[str], queries,
                 subsets: dict[str, list[str]], **weights) -> dict[str, list[str]]:
    """Each query's subset members (reference excluded) sorted by fused stage-1 score, computed on the
    members only (never the full [Q, N] matrix)."""
    from cir.retrieve import fuse_scores
    pos = {i: n for n, i in enumerate(corpus_ids)}
    weights = dict(weights)
    instr = weights.pop("instr_emb", None)
    comb = weights.pop("comb_emb", None)
    out = {}
    for r, q in enumerate(queries):
        refs = set(q.ref_ids)
        mem = [m for m in subsets.get(q.qid, []) if m in pos and m not in refs]
        if not mem:
            out[q.qid] = []
            continue
        sc = fuse_scores(T[r:r + 1], R[r:r + 1], corpus[[pos[m] for m in mem]],
                         instr_emb=None if instr is None else instr[r:r + 1],
                         comb_emb=None if comb is None else comb[r:r + 1], **weights)[0]
        order = np.argsort(-sc, kind="stable")
        out[q.qid] = [mem[i] for i in order]
    return out


def extend_for_subset(ranked: dict[str, list[str]], subset_rank: dict[str, list[str]]) -> dict[str, list[str]]:
    """Append the subset members missing from the top-k, in stage-1 order, so Recall_subset sees every member.
    Exact: members below the top-k keep their stage-1 order, which the re-ranker never touches."""
    out = {}
    for qid, ids in ranked.items():
        seen = set(ids)
        out[qid] = ids + [i for i in subset_rank.get(qid, []) if i not in seen]
    return out


def load_ground_truth(split: str):
    """(gt, subsets) or (None, None). Codabench gt.csv first, else the official CIRR json."""
    gt_csv = CODABENCH / SPLIT_DIRS[split] / "gt.csv"
    if split not in OFFICIAL_SPLITS:  # private (PinPoint): gt only if a gt.csv is ever released
        return (load_gt(gt_csv), None) if gt_csv.exists() else (None, None)
    off = DATA / "cirr_official" / f"cap.rc2.{OFFICIAL_SPLITS[split]}.json"
    prefix = f"cirr:{OFFICIAL_SPLITS[split]}:q:"
    if gt_csv.exists():
        subsets = load_cirr_official(off, prefix)[1] if off.exists() else None
        return load_gt(gt_csv), subsets
    if off.exists():
        return load_cirr_official(off, prefix)
    return None, None


# ----------------------------------------------------------------------------- pipeline

class Pipeline:
    def __init__(self, cfg: dict, run_name: str, limit: int | None, device: str | None):
        self.cfg = cfg
        self.split = cfg.get("split", "public")
        if self.split not in SPLIT_DIRS:
            raise SystemExit(f"unknown split {self.split!r} (choose from {list(SPLIT_DIRS)})")
        self.split_dir = CODABENCH / SPLIT_DIRS[self.split]
        self.images_csv = self.split_dir / "images.csv"
        self.all_queries = load_queries(self.split_dir / "queries.csv")
        self.queries = self.all_queries[:limit] if limit else self.all_queries
        self.qids = [q.qid for q in self.queries]
        self.corpus_ids = [i for i, _ in load_image_index(self.images_csv)]
        self.paths = CachePaths(cfg, self.split)
        self.run_dir = OUTPUTS / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.device = device or self._default_device()
        self._store = self._enc = self._vlm = self._comb = None
        self._load_seconds = 0.0
        self.eff = read_json(self.run_dir / "efficiency.json", None) or {}
        self.eff.setdefault("stages", {})
        self.eff.setdefault("params", {})
        self.eff.setdefault("model_load_seconds", {})
        self.eff["mem_unit"] = "GiB"

    # --- resources (lazy; load time is kept out of per-query latency) -----------------------
    @staticmethod
    def _default_device() -> str:
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _cuda(self):
        if self.device != "cuda":
            return None
        try:
            import torch
            return torch.cuda if torch.cuda.is_available() else None
        except ImportError:
            return None

    def _loaded(self, what: str, t0: float):
        dt = time.time() - t0
        self._load_seconds += dt
        self.eff["model_load_seconds"][what] = round(dt, 2)
        return dt

    def store(self):
        if self._store is None:
            from cir.data import ImageStore
            t = time.time()
            root = self.cfg.get("data", {}).get("image_root") or IMAGE_ROOT
            shards = sorted((DATA / "hf" / "cirr_imgs" / "data").glob(f"{HF_SPLITS[self.split]}-*.parquet")) if self.split in HF_SPLITS else []
            if root:
                self._store = ImageStore.from_folder(root, self.images_csv)
            elif shards:
                self._store = ImageStore.from_parquet(shards, self.images_csv)
            elif (DATA / "images").exists():
                self._store = ImageStore.from_folder(DATA / "images", self.images_csv)
            else:
                raise SystemExit(f"no images: run scripts/fetch_data.py (looked in {DATA / 'hf' / 'cirr_imgs'})")
            log(f"image store: {len(self._store)} images ({self._loaded('image_store', t):.1f}s)")
        return self._store

    def encoder(self):
        if self._enc is None:
            import torch
            from cir.index import SigLIPEncoder
            t = time.time()
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self._enc = SigLIPEncoder(self.paths.ret_id, device=self.device, dtype=dtype)
            log(f"loaded retriever {self.paths.ret_id} ({self._loaded('retriever', t):.1f}s)")
            self._record_params("retriever", self.paths.ret_id, self._enc)
        return self._enc

    def vlm(self):
        if self._vlm is None:
            from cir.querygen import QwenVLM
            t = time.time()
            v = self.cfg["vlm"]
            self._vlm = QwenVLM(v["model_id"], dtype=v.get("dtype", "bfloat16"), device=self.device,
                                max_pixels=int(v.get("max_pixels", 401408)))
            log(f"loaded VLM {v['model_id']} ({self._loaded('vlm', t):.1f}s)")
            self._record_params("vlm", v["model_id"], self._vlm)
        return self._vlm

    def combiner(self):
        if self._comb is None:
            from cir.combiner import Combiner
            _, ck = combiner_settings(self.cfg)
            if ck is None or not ck.exists():
                raise SystemExit(f"combiner.enabled but no checkpoint at {ck}: run scripts/train_combiner.py "
                                 f"or set combiner.ckpt")
            t = time.time()
            self._comb = Combiner.load(ck, self.device)
            log(f"loaded combiner {ck} ({self._loaded('combiner', t):.1f}s, {self._comb.count_params():,} params)")
            self.eff["params"]["combiner"] = {"model_id": f"combiner:{file_hash(ck)}", "path": str(ck),
                                              "n": self._comb.count_params()}
            assert_budget(count_params(*[x for x in (self._enc, self._vlm, self._comb) if x is not None]))
        return self._comb

    def _record_params(self, role: str, model_id: str, obj):
        n = count_params(obj)
        self.eff["params"][role] = {"model_id": model_id, "n": n}
        known = read_json(self.paths.params, {}) or {}
        known[model_id] = n
        write_json(self.paths.params, known)
        assert_budget(count_params(*[x for x in (self._enc, self._vlm, self._comb) if x is not None]))

    def total_params(self) -> dict:
        """Params of every model in the configured pipeline (VLM + retriever), from this run,
        cache/params.json, or a weight-free meta-device count."""
        known = read_json(self.paths.params, {}) or {}
        parts = {}
        for role, mid in (("vlm", self.paths.vlm_id), ("retriever", self.paths.ret_id)):
            rec = self.eff["params"].get(role)
            n = rec["n"] if rec and rec.get("model_id") == mid else known.get(mid)
            if n is None:
                n = meta_param_count(mid, role)
            parts[role] = {"model_id": mid, "n": n}
        cw, ck = combiner_settings(self.cfg)
        if cw:  # the trained head counts towards the cap too
            rec = self.eff["params"].get("combiner")
            n = rec["n"] if rec and rec.get("path") == str(ck) else None
            if n is None and ck.exists():
                side = read_json(ck.with_suffix(".json"), {}) or {}
                n = side.get("params")
                if n is None:
                    from cir.combiner import Combiner
                    n = Combiner.load(ck).count_params()
            parts["combiner"] = {"model_id": f"combiner:{file_hash(ck)}", "n": n}
        if any(p["n"] is None for p in parts.values()):
            return {"components": parts, "total": None, "cap": CAP, "within_budget": None}
        total = sum(p["n"] for p in parts.values())
        assert_budget(total)
        return {"components": parts, "total": total, "total_B": round(total / 1e9, 3), "cap": CAP,
                "within_budget": True}

    def _note_peak(self, peak_gib: float | None):
        if peak_gib is not None:
            self.eff["peak_gpu_mem_gb"] = round(max(peak_gib, self.eff.get("peak_gpu_mem_gb") or 0.0), 3)

    # --- timing ---------------------------------------------------------------------------
    @contextmanager
    def stage(self, name: str, n_items: int):
        """Times a per-query stage. The body may set info["n_computed"] (queries actually processed) and
        info["ms_per_query"] (a measured latency that overrides (seconds - load) / n_computed)."""
        cuda = self._cuda()
        if cuda:
            cuda.synchronize()
            cuda.reset_peak_memory_stats()
        load0, t0 = self._load_seconds, time.time()
        info: dict = {}
        yield info
        if cuda:
            cuda.synchronize()
        dt = time.time() - t0
        load = self._load_seconds - load0
        peak = cuda.max_memory_allocated() / GIB if cuda else None
        n_comp = info.pop("n_computed", n_items)
        ms = info.pop("ms_per_query", None)
        if ms is None and n_comp:
            ms = 1000 * (dt - load) / n_comp
        entry = {"seconds": round(dt, 3), "load_seconds": round(load, 3), "n_queries": n_items,
                 "n_computed": n_comp, "ms_per_query": round(ms, 2) if ms is not None else None,
                 "peak_gpu_mem_gb": round(peak, 3) if peak is not None else None, **info}
        prev = self.eff["stages"].get(name)
        if n_comp == 0 and prev and prev.get("n_computed"):
            entry = {**prev, "last_run": "cached"}  # keep the measured latency
        self.eff["stages"][name] = entry
        self._note_peak(peak)
        log(f"stage={name} n={n_items} computed={n_comp} time={dt:.1f}s (load {load:.1f}s) "
            f"ms/q={entry['ms_per_query'] if entry['ms_per_query'] is not None else '-'} "
            f"peak={'%.2fGiB' % peak if peak is not None else '-'}"
            + "".join(f" {k}={v}" for k, v in info.items() if not isinstance(v, (dict, list))))

    # --- stages ---------------------------------------------------------------------------
    def run_index(self):
        """Offline indexing: reported under offline_indexing (seconds, ms/image, peak), not per query."""
        from cir.index import build_index, load_index
        p = self.paths
        if p.index.exists():
            ids, _ = load_index(p.index)
            if set(self.corpus_ids) <= set(ids):
                log(f"stage=index cached ({len(ids)} images) {p.index}")
                self._note_indexing()
                return
        store, enc = self.store(), self.encoder()
        stats = build_index(store, enc, p.index, batch_size=int(self.cfg["retriever"].get("batch_size", 64)))
        stats = {**stats, "model_id": p.ret_id, "gpu": gpu_name(),
                 "model_load_seconds": self.eff["model_load_seconds"].get("retriever")}
        write_json(p.index_stats, stats)
        self._note_indexing()
        oi = self.eff["offline_indexing"]
        log(f"stage=index n={oi['n_images']} time={oi['seconds']:.1f}s ms/image={oi['ms_per_image']} "
            f"peak={oi['peak_gpu_mem_gb']}GiB -> {p.index}")

    def _note_indexing(self):
        s = read_json(self.paths.index_stats, None)
        if not s:
            return
        n, sec = s.get("n") or 0, s.get("seconds")
        peak = s.get("peak_mem_gb")  # cir.index reports GiB
        self.eff["offline_indexing"] = {
            "n_images": n, "seconds": round(sec, 2) if sec else sec,
            "ms_per_image": round(1000 * sec / n, 2) if n and sec else None,
            "peak_gpu_mem_gb": round(peak, 3) if peak is not None else None,
            "model_load_seconds": s.get("model_load_seconds"), "gpu": s.get("gpu"), "model_id": s.get("model_id")}
        self._note_peak(peak if self.device == "cuda" else None)

    def run_querygen(self):
        from cir.querygen import generate_descriptions
        p, v = self.paths, self.cfg["vlm"]
        done = read_descriptions(p.descriptions)
        todo = [q for q in self.queries if q.qid not in done]
        if todo:  # load before timing so per-query latency excludes model and image-store loading
            vlm, store = self.vlm(), self.store()
        with self.stage("querygen", len(self.queries)) as info:
            if todo:
                stats: dict = {}
                generate_descriptions(vlm, todo, store, p.descriptions, batch_size=int(v.get("batch_size", 16)),
                                      max_new_tokens=int(v.get("max_new_tokens", 64)), stats=stats,
                                      prompt_version=prompt_version(v))
                if stats.get("n"):
                    info["ms_per_query"] = 1000 * stats["seconds"] / stats["n"]
            info["n_computed"] = len(todo)

    def _text_emb(self, npy: Path, texts: dict[str, str], bs: int) -> tuple[np.ndarray, int]:
        """Cached SigLIP text embeddings for self.queries; re-encode rows whose text changed."""
        rows, cached_txt = load_emb(npy)
        todo = [q for q in self.qids if q not in rows or cached_txt.get(q) != texts[q]]
        if todo:
            emb = self.encoder().encode_texts([texts[q] for q in todo], batch_size=bs)
            for q, e in zip(todo, emb):
                rows[q] = e
                cached_txt[q] = texts[q]
            save_emb(npy, rows, cached_txt)
        return np.stack([rows[q] for q in self.qids]).astype(np.float32), len(todo)

    def run_retrieve(self):
        from cir.retrieve import retrieve_chunked
        p = self.paths
        if not p.index.exists():
            raise SystemExit(f"missing index {p.index}: run --stages index first")
        descs = read_descriptions(p.descriptions)
        missing = [q for q in self.qids if q not in descs]
        if missing:
            raise SystemExit(f"{len(missing)} queries have no description in {p.descriptions}: run querygen first")
        ids, corpus = load_corpus_index(p.index, self.corpus_ids)
        tw, iw, inw = fusion_weights(self.cfg)
        cw, ck = combiner_settings(self.cfg)
        if cw:
            self.combiner()  # load before timing
        bs = int(self.cfg["retriever"].get("text_batch_size", 128))
        K = stage1_k(self.cfg)
        R_all = ref_embeddings(self.all_queries, ids, corpus)  # index lookups, no model
        R = R_all[: len(self.queries)]                          # self.queries is a prefix of all_queries
        prev = self.eff["stages"].get("retrieve", {})
        with self.stage("retrieve", len(self.queries)) as info:
            t, load0 = time.time(), self._load_seconds
            T, n_new = self._text_emb(p.desc_emb, {q: descs[q] for q in self.qids}, bs)
            I = C = None
            if inw > 0 or cw:  # the combiner needs the instruction embeddings too
                I, n_new_i = self._text_emb(p.instr_emb, {q.qid: q.text for q in self.queries}, bs)
                n_new = max(n_new, n_new_i)
            enc_sec = time.time() - t - (self._load_seconds - load0)
            t = time.time()
            if cw:  # trained head on (mean reference emb, instruction emb); timed with the search
                C = combiner_queries(ck, R, I, model=self.combiner())
            weights = dict(text_weight=tw, image_weight=iw, instr_emb=I if inw > 0 else None, instr_weight=inw,
                           comb_emb=C, comb_weight=cw)
            top_ids, top_sc = retrieve_chunked(T, R, corpus, self.queries, ids, K, chunk=512, **weights)
            search_ms = 1000 * (time.time() - t) / len(self.queries)
            enc_ms = 1000 * enc_sec / n_new if n_new else prev.get("encode_ms_per_query")
            info.update(n_computed=len(self.queries), desc_encoded=n_new, k=K,
                        encode_ms_per_query=round(enc_ms, 2) if enc_ms is not None else None,
                        search_ms_per_query=round(search_ms, 3),
                        ms_per_query=(enc_ms or 0.0) + search_ms)
        # bookkeeping outside the timed block
        if I is None and self._enc is not None:  # cache instruction embeddings for tune_fusion
            self._text_emb(p.instr_emb, {q.qid: q.text for q in self.queries}, bs)
        save_emb(p.ref_emb, {q.qid: R_all[i] for i, q in enumerate(self.all_queries)},
                 {q.qid: "|".join(q.ref_ids) for q in self.all_queries})
        s1 = load_stage1(p.stage1)
        fp = {"index": index_fingerprint(p.index), "corpus_n": len(ids)}
        if cw:
            fp["combiner"] = file_hash(ck)
        if s1.get("fingerprint") != fp:  # index changed: drop every cached result
            s1["results"], s1["subset_rank"] = {}, {}
        s1.update({"fingerprint": fp, "fusion": {"text_weight": tw, "image_weight": iw, "instruction_weight": inw,
                                                 "combiner_weight": cw}, "k": K})
        n_short = 0
        for r, q in enumerate(self.queries):
            refs = set(q.ref_ids)
            keep = [(i, float(s)) for i, s in zip(top_ids[r], top_sc[r]) if np.isfinite(s) and i not in refs]
            n_short += len(keep) < min(K, len(ids))
            s1["results"][q.qid] = {"ids": [i for i, _ in keep], "scores": [s for _, s in keep],
                                    "desc": text_hash(descs[q.qid])}
        if n_short:
            log(f"note: {n_short} queries have fewer than {K} stage-1 results after removing references")
        _, subsets = load_ground_truth(self.split)
        if subsets:
            s1["subset_rank"].update(subset_ranks(T, R, corpus, ids, self.queries, subsets, **weights))
        write_json(p.stage1, s1, indent=None)

    def run_rerank(self):
        r = self.cfg["rerank"]
        if not r.get("enabled", False):
            log("stage=rerank skipped (rerank.enabled=false)")
            return
        from cir.rerank import rerank
        p, top_k = self.paths, int(r.get("top_k", 20))
        s1 = self._need_stage1()
        done = read_rerank(p.rerank, p.vlm_id)
        todo = [q for q in self.queries
                if not all(c in done.get(q.qid, {}) for c in s1["results"][q.qid]["ids"][:top_k])]
        if todo:  # load before timing so per-query latency excludes model and image-store loading
            vlm, store = self.vlm(), self.store()
        with self.stage("rerank", len(self.queries)) as info:
            if todo:
                cands = [s1["results"][q.qid]["ids"][:top_k] for q in todo]
                stats: dict = {}
                kw = {"batch_size": int(r.get("batch_size", 8)), "stats": stats,
                      "prompt_version": prompt_version(r)}
                params = inspect.signature(rerank).parameters
                if "max_pixels" in params:
                    kw["max_pixels"] = int(r.get("max_pixels", RERANK_MAX_PIXELS))
                else:
                    log("note: cir.rerank.rerank() takes no max_pixels; rerank.max_pixels is ignored")
                rerank(vlm, todo, cands, store, p.rerank, **kw)
                n_pairs = stats.get("n_pairs", 0)
                if n_pairs:  # partial cache hits score only new candidates: report per pair, scaled to top_k
                    ms_pair = 1000 * stats["seconds"] / n_pairs
                    info.update(n_pairs=n_pairs, ms_per_pair=round(ms_pair, 2), ms_per_query=ms_pair * top_k)
            info["n_computed"] = len(todo)
            info["top_k"] = top_k

    def _need_stage1(self) -> dict:
        p = self.paths
        s1 = load_stage1(p.stage1)
        descs = read_descriptions(p.descriptions)
        fp = index_fingerprint(p.index) if p.index.exists() else None
        stale = stale_stage1(s1, self.qids, descs, fp)
        if stale:
            raise SystemExit(f"{len(stale)} queries missing or stale in {p.stage1} (index or descriptions changed): "
                             f"run --stages retrieve first")
        return s1

    def rankings(self) -> tuple[dict, dict, dict]:
        """(final ranking, stage-1 ranking, subset_rank)."""
        s1 = self._need_stage1()
        stage1_rank = {q: list(s1["results"][q]["ids"]) for q in self.qids}
        r = self.cfg["rerank"]
        if not r.get("enabled", False):
            self.eff["n_reranked"] = 0
            return stage1_rank, stage1_rank, s1["subset_rank"]
        from cir.rerank import combine
        rows = read_rerank(self.paths.rerank, self.paths.vlm_id)
        final, n_rr = final_ranking(s1, rows, self.qids, int(r.get("top_k", 20)), float(r.get("weight", 1.0)),
                                    combine)
        if n_rr < len(self.qids):
            log(f"warning: {len(self.qids) - n_rr}/{len(self.qids)} queries have no re-rank scores "
                f"in {self.paths.rerank}; they keep the stage-1 order")
        self.eff["n_reranked"] = n_rr
        return final, stage1_rank, s1["subset_rank"]

    def _subset_ranks_from_cache(self, qids: list[str], subsets: dict) -> dict[str, list[str]]:
        """Recompute subset rankings from cached embeddings (no model) for queries the stage-1 cache lacks."""
        p = self.paths
        ids, corpus = load_corpus_index(p.index, self.corpus_ids)
        desc_rows, _ = load_emb(p.desc_emb)
        instr_rows, _ = load_emb(p.instr_emb)
        tw, iw, inw = fusion_weights(self.cfg)
        cw, ck = combiner_settings(self.cfg)
        qs = [q for q in self.queries if q.qid in set(qids)]
        need_i = inw > 0 or cw
        if any(q.qid not in desc_rows for q in qs) or (need_i and any(q.qid not in instr_rows for q in qs)):
            raise SystemExit("Recall_subset needs cached embeddings for every query: run --stages retrieve first")
        T = np.stack([desc_rows[q.qid] for q in qs]).astype(np.float32)
        I = np.stack([instr_rows[q.qid] for q in qs]).astype(np.float32) if need_i else None
        R = ref_embeddings(qs, ids, corpus)
        C = combiner_queries(ck, R, I, model=self.combiner()) if cw else None
        return subset_ranks(T, R, corpus, ids, qs, subsets, text_weight=tw, image_weight=iw,
                            instr_emb=I if inw > 0 else None, instr_weight=inw, comb_emb=C, comb_weight=cw)

    def run_eval(self):
        gt, subsets = load_ground_truth(self.split)
        if not gt:
            log(f"stage=eval skipped: no ground truth for split {self.split}")
            return
        gt = {q: gt[q] for q in self.qids if q in gt}
        if not gt:
            log("stage=eval skipped: none of the queries has ground truth")
            return
        final, s1, sub_rank = self.rankings()
        if subsets:
            lacking = [q for q in gt if q in subsets and q not in sub_rank]
            if lacking:
                log(f"computing subset rankings for {len(lacking)} queries from cached embeddings")
                sub_rank = {**sub_rank, **self._subset_ranks_from_cache(lacking, subsets)}

        def score(ranked):
            m = evaluate(ranked, gt)
            if subsets:
                m.update(recall_subset_at_k(extend_for_subset(ranked, sub_rank), gt, subsets))
            return {k: round(v, 3) for k, v in m.items()}

        mf = score(final)
        n_rr = self.eff.get("n_reranked", 0)
        out = {"n_queries": len(gt), "n_reranked": n_rr, "final": mf}
        if n_rr:
            out["stage1"] = score(s1)
        write_json(self.run_dir / "metrics.json", out)
        log(f"stage=eval n={len(gt)} -> {self.run_dir / 'metrics.json'}")
        keys = ["R@1", "R@5", "R@10", "R@50", "mAP@10", "Rsub@1"]
        log("metrics final: " + " ".join(f"{k}={mf[k]:.2f}" for k in keys if k in mf))
        if "stage1" in out:
            log("metrics stage1: " + " ".join(f"{k}={out['stage1'][k]:.2f}" for k in keys if k in out["stage1"]))

    def run_submit(self):
        from cir.submission import submission_zip_name, validate_submission, write_submission
        o = self.cfg["output"]
        fmt, k = o.get("format", "codabench"), int(o.get("k", 50))
        final, _, _ = self.rankings()
        path = self.run_dir / ("submission.json" if fmt == "cirr_json" else "submission.csv")
        zname = submission_zip_name(self.split, self.run_dir.name) if fmt == "codabench" else None
        write_submission(final, path, fmt=fmt, k=k, zip_name=zname,
                         manifest={"split": self.split, "run": self.run_dir.name, "script": "run_pipeline.py"})
        problems = validate_submission(path, self.queries, self.corpus_ids, k=k)
        partial = len(self.queries) < len(self.all_queries)
        log(f"stage=submit wrote {path} ({len(final)} queries, k={k}, fmt={fmt}); "
            f"validation: {'OK' if not problems else f'{len(problems)} problems'}"
            + (" for the --limit subset only" if partial else ""))
        if partial:
            log(f"WARNING: PARTIAL submission ({len(self.queries)}/{len(self.all_queries)} queries, --limit); "
                f"Codabench will reject it. Rerun submit without --limit.")
        for pr in problems[:20]:
            log(f"  problem: {pr}")
        self.eff["submission"] = {"path": str(path), "problems": len(problems), "n_queries": len(self.queries),
                                  "total_queries": len(self.all_queries), "partial": partial}
        if problems:
            raise SystemExit("submission failed validation")

    # --- outputs --------------------------------------------------------------------------
    def write_outputs(self, args, stages: list[str]):
        self.eff["gpu"] = gpu_name()
        self.eff["device"] = self.device
        try:
            self.eff["total_params"] = self.total_params()
        except AssertionError:
            raise
        except Exception as e:  # noqa: BLE001 - params are best effort when no model was loaded
            self.eff["total_params"] = {"total": None, "error": str(e)}
        self.eff["split"] = self.split
        self.eff["n_queries"] = len(self.queries)
        write_json(self.run_dir / "efficiency.json", self.eff)
        cfg_out = {"config": self.cfg, "stages": stages, "limit": args.limit, "run_name": args.run_name,
                   "config_path": str(args.config), "overrides": args.override, "cir_root": str(ROOT),
                   "cache": {k: str(v) for k, v in vars(self.paths).items() if isinstance(v, Path)}}
        write_json(self.run_dir / "config.json", cfg_out)


def gpu_name() -> str | None:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


def meta_param_count(model_id: str, role: str) -> int | None:
    """Count parameters from the model config without downloading weights (meta device)."""
    try:
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModel, AutoModelForImageTextToText
        conf = AutoConfig.from_pretrained(model_id)
        cls = AutoModelForImageTextToText if role == "vlm" else AutoModel
        with init_empty_weights():
            m = cls.from_config(conf)
        return count_params(m)
    except Exception as e:  # noqa: BLE001
        log(f"warning: could not count params of {model_id} without loading it ({type(e).__name__})")
        return None


def default_run_name(cfg: dict, limit: int | None) -> str:
    short = lambda m: m.split("/")[-1]  # noqa: E731
    name = f"{cfg.get('split', 'public')}-{short(cfg['vlm']['model_id'])}-{short(cfg['retriever']['model_id'])}"
    return name + (f"-limit{limit}" if limit else "")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="run_pipeline.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "default.yaml"))
    ap.add_argument("--stages", default=",".join(STAGES),
                    help=f"comma-separated subset of {','.join(STAGES)} (default: all)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N queries (quick runs)")
    ap.add_argument("--run-name", default=None,
                    help="outputs/<run-name>/ (default: <split>-<vlm>-<retriever>[-limitN])")
    ap.add_argument("--override", nargs="+", action="append", default=[], metavar="KEY=VALUE",
                    help="config override with dotted keys, e.g. fusion.image_weight=0.2 vlm.model_id=...")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.override = [x for group in args.override for x in group]
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        raise SystemExit(f"unknown stages {bad}; choose from {STAGES}")
    stages = [s for s in STAGES if s in stages]  # canonical order
    cfg = apply_overrides(load_config(args.config), args.override)
    args.run_name = args.run_name or default_run_name(cfg, args.limit)
    pipe = Pipeline(cfg, args.run_name, args.limit, args.device)
    log(f"run={args.run_name} split={pipe.split} queries={len(pipe.queries)} stages={','.join(stages)} "
        f"device={pipe.device} root={ROOT}")
    try:
        for s in stages:
            getattr(pipe, f"run_{s}")()
    finally:
        pipe.write_outputs(args, stages)
        log(f"wrote {pipe.run_dir / 'efficiency.json'} and config.json")


if __name__ == "__main__":
    main()
