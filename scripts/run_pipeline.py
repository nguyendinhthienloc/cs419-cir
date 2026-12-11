r"""End-to-end CIR pipeline CLI.

    python scripts/run_pipeline.py --config configs/default.yaml \
        --stages index,querygen,retrieve,rerank,eval,submit [--limit N] [--run-name NAME] \
        [--override fusion.image_weight=0.2 vlm.model_id=Qwen/Qwen2-VL-2B-Instruct]

Stages (each loads earlier caches, so they can run in separate invocations):
  index     SigLIP image index of the corpus           -> cache/<retriever>/index_<split>.npz
  querygen  VLM target descriptions (resumable JSONL)  -> cache/<vlm>/descriptions_<split>.jsonl
  retrieve  description/ref/instruction embeddings, fused stage-1 top-k
                                                       -> cache/<vlm>+<retriever>/desc_emb_*.npy, stage1_*.json
                                                          cache/<retriever>/ref_emb_*.npy, instr_emb_*.npy
  rerank    VLM yes/no re-rank of the stage-1 top rerank.top_k -> cache/<vlm>/rerank_<split>.jsonl
  eval      metrics vs. ground truth (official val json or gt.csv), if any -> outputs/<run>/metrics.json
  submit    submission file + validation               -> outputs/<run>/submission.csv
Every invocation also writes outputs/<run>/{efficiency.json, config.json}.
Models load only when a stage needs them; the VLM is loaded once and shared by querygen and rerank.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cir.config import CACHE, CODABENCH, DATA, OUTPUTS, REPO, ROOT, load_config  # noqa: E402
from cir.data import load_cirr_official, load_gt, load_image_index, load_queries  # noqa: E402
from cir.metrics import evaluate, recall_subset_at_k  # noqa: E402
from cir.params import CAP, assert_budget, count_params  # noqa: E402

STAGES = ["index", "querygen", "retrieve", "rerank", "eval", "submit"]
SPLIT_DIRS = {"public": "public-inputs", "train": "train-data"}
HF_SPLITS = {"public": "val", "train": "train"}       # royokong/cirr_imgs parquet shard prefix
OFFICIAL_SPLITS = {"public": "val", "train": "train"}  # cap.rc2.<split>.json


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


# ----------------------------------------------------------------------------- cache helpers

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
    (cir.rerank appends partial rows when new candidates are scored)."""
    out: dict[str, dict[str, float]] = {}
    for r in read_jsonl(path):
        if "qid" not in r or "scores" not in r or (model_id and r.get("model", model_id) != model_id):
            continue
        out.setdefault(r["qid"], {}).update(zip(r["cands"], map(float, r["scores"])))
    return out


def _sidecar(npy: Path) -> Path:
    return npy.with_suffix(".meta.json")


def load_emb(npy: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """npy [N, D] + sidecar {"qids": [...], "texts": [...]} -> ({qid: row}, {qid: text})."""
    if not npy.exists() or not _sidecar(npy).exists():
        return {}, {}
    emb = np.load(npy)
    meta = json.load(open(_sidecar(npy), encoding="utf-8"))
    qids, texts = meta["qids"], meta.get("texts") or [""] * len(meta["qids"])
    return {q: emb[i] for i, q in enumerate(qids)}, dict(zip(qids, texts))


def save_emb(npy: Path, rows: dict[str, np.ndarray], texts: dict[str, str]):
    npy.parent.mkdir(parents=True, exist_ok=True)
    qids = list(rows)
    np.save(npy, np.stack([rows[q] for q in qids]).astype(np.float32))
    json.dump({"qids": qids, "texts": [texts.get(q, "") for q in qids]},
              open(_sidecar(npy), "w", encoding="utf-8"))


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def ref_embeddings(queries, corpus_ids: list[str], corpus: np.ndarray) -> np.ndarray:
    """Mean of each query's reference image embeddings from the index, renormalised."""
    pos = {i: n for n, i in enumerate(corpus_ids)}
    out = np.zeros((len(queries), corpus.shape[1]), np.float32)
    for r, q in enumerate(queries):
        rows = [pos[i] for i in q.ref_ids if i in pos]
        if rows:
            out[r] = corpus[rows].astype(np.float32).mean(0)
    return l2n(out)


def fusion_key(cfg: dict) -> str:
    f = cfg["fusion"]
    return (f"tw{float(f.get('text_weight', 1.0)):g}_iw{float(f.get('image_weight', 0.0)):g}"
            f"_inw{float(f.get('instruction_weight', 0.0)):g}_k{stage1_k(cfg)}")


def stage1_k(cfg: dict) -> int:
    return max(int(cfg["rerank"].get("top_k", 0)), int(cfg["output"].get("k", 50)))


class CachePaths:
    def __init__(self, cfg: dict, split: str):
        self.split = split
        self.vlm_id = cfg["vlm"]["model_id"]
        self.ret_id = cfg["retriever"]["model_id"]
        self.ret = CACHE / tag(self.ret_id)
        self.vlm = CACHE / tag(self.vlm_id)
        self.pair = CACHE / f"{tag(self.vlm_id)}+{tag(self.ret_id)}"
        fk = fusion_key(cfg)
        self.index = self.ret / f"index_{split}.npz"
        self.index_stats = self.ret / f"index_{split}.stats.json"
        self.ref_emb = self.ret / f"ref_emb_{split}.npy"
        self.instr_emb = self.ret / f"instr_emb_{split}.npy"
        self.descriptions = self.vlm / f"descriptions_{split}.jsonl"
        self.desc_emb = self.pair / f"desc_emb_{split}.npy"
        self.stage1 = self.pair / f"stage1_{split}_{fk}.json"
        # re-rank scores depend only on (query, candidate), so one cache serves every fusion setting
        self.rerank = self.vlm / f"rerank_{split}.jsonl"
        self.params = CACHE / "params.json"


def load_stage1(path: Path) -> dict:
    if not path.exists():
        return {"results": {}, "subset_rank": {}}
    return json.load(open(path, encoding="utf-8"))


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
    instr = weights.pop("instr_emb", None)
    refs_of = {q.qid: set(q.ref_ids) for q in queries}
    out = {}
    for r, q in enumerate(queries):
        mem = [m for m in subsets.get(q.qid, []) if m in pos and m not in refs_of[q.qid]]
        if not mem:
            out[q.qid] = []
            continue
        sc = fuse_scores(T[r:r + 1], R[r:r + 1], corpus[[pos[m] for m in mem]],
                         instr_emb=None if instr is None else instr[r:r + 1], **weights)[0]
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
    if gt_csv.exists():
        gt = load_gt(gt_csv)
        off = DATA / "cirr_official" / f"cap.rc2.{OFFICIAL_SPLITS[split]}.json"
        subsets = load_cirr_official(off, f"cirr:{OFFICIAL_SPLITS[split]}:q:")[1] if off.exists() else None
        return gt, subsets
    off = DATA / "cirr_official" / f"cap.rc2.{OFFICIAL_SPLITS[split]}.json"
    if off.exists():
        return load_cirr_official(off, f"cirr:{OFFICIAL_SPLITS[split]}:q:")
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
        self._store = self._enc = self._vlm = None
        self._load_seconds = 0.0
        eff_path = self.run_dir / "efficiency.json"
        self.eff = json.load(open(eff_path, encoding="utf-8")) if eff_path.exists() else {}
        self.eff.setdefault("stages", {})
        self.eff.setdefault("params", {})
        self.eff.setdefault("model_load_seconds", {})

    # --- resources (lazy) ---------------------------------------------------------------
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

    def store(self):
        if self._store is None:
            from cir.data import ImageStore
            t = time.time()
            root = self.cfg.get("data", {}).get("image_root")
            shards = sorted((DATA / "hf" / "cirr_imgs" / "data").glob(f"{HF_SPLITS[self.split]}-*.parquet"))
            if root:
                self._store = ImageStore.from_folder(root, self.images_csv)
            elif shards:
                self._store = ImageStore.from_parquet(shards, self.images_csv)
            elif (DATA / "images").exists():
                self._store = ImageStore.from_folder(DATA / "images", self.images_csv)
            else:
                raise SystemExit(f"no images: run scripts/fetch_data.py (looked in {shards and shards[0] or DATA})")
            log(f"image store: {len(self._store)} images ({time.time() - t:.1f}s)")
        return self._store

    def encoder(self):
        if self._enc is None:
            import torch
            from cir.index import SigLIPEncoder
            t = time.time()
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self._enc = SigLIPEncoder(self.paths.ret_id, device=self.device, dtype=dtype)
            dt = time.time() - t
            self._load_seconds += dt
            self.eff["model_load_seconds"]["retriever"] = round(dt, 2)
            self._record_params("retriever", self.paths.ret_id, self._enc)
            log(f"loaded retriever {self.paths.ret_id} ({dt:.1f}s)")
        return self._enc

    def vlm(self):
        if self._vlm is None:
            from cir.querygen import QwenVLM
            t = time.time()
            v = self.cfg["vlm"]
            self._vlm = QwenVLM(v["model_id"], dtype=v.get("dtype", "bfloat16"), device=self.device,
                                max_pixels=int(v.get("max_pixels", 401408)))
            dt = time.time() - t
            self._load_seconds += dt
            self.eff["model_load_seconds"]["vlm"] = round(dt, 2)
            self._record_params("vlm", v["model_id"], self._vlm)
            log(f"loaded VLM {v['model_id']} ({dt:.1f}s)")
        return self._vlm

    def _record_params(self, role: str, model_id: str, obj):
        n = count_params(obj)
        self.eff["params"][role] = {"model_id": model_id, "n": n}
        known = json.load(open(self.paths.params, encoding="utf-8")) if self.paths.params.exists() else {}
        known[model_id] = n
        self.paths.params.parent.mkdir(parents=True, exist_ok=True)
        json.dump(known, open(self.paths.params, "w", encoding="utf-8"), indent=1)
        assert_budget(count_params(*[x for x in (self._enc, self._vlm) if x is not None]))

    def total_params(self) -> dict:
        """Params of every model in the configured pipeline (VLM + retriever), from this run,
        cache/params.json, or a weight-free meta-device count."""
        known = json.load(open(self.paths.params, encoding="utf-8")) if self.paths.params.exists() else {}
        parts = {}
        for role, mid in (("vlm", self.paths.vlm_id), ("retriever", self.paths.ret_id)):
            rec = self.eff["params"].get(role)
            n = rec["n"] if rec and rec.get("model_id") == mid else known.get(mid)
            if n is None:
                n = meta_param_count(mid, role)
            parts[role] = {"model_id": mid, "n": n}
        if any(p["n"] is None for p in parts.values()):
            return {"components": parts, "total": None, "cap": CAP, "within_budget": None}
        total = sum(p["n"] for p in parts.values())
        assert_budget(total)
        return {"components": parts, "total": total, "total_B": round(total / 1e9, 3), "cap": CAP,
                "within_budget": True}

    # --- timing ---------------------------------------------------------------------------
    @contextmanager
    def stage(self, name: str, n_items: int):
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
        peak = cuda.max_memory_allocated() / 1e9 if cuda else None
        n_comp = info.pop("n_computed", n_items)
        entry = {"seconds": round(dt, 3), "model_load_seconds": round(load, 3), "n_queries": n_items,
                 "n_computed": n_comp,
                 "ms_per_query": round(1000 * (dt - load) / n_comp, 2) if n_comp else None,
                 "peak_gpu_mem_gb": round(peak, 3) if peak is not None else None, **info}
        prev = self.eff["stages"].get(name)
        if n_comp == 0 and prev and prev.get("n_computed"):
            entry = {**prev, "last_run": "cached"}  # keep the measured latency
        self.eff["stages"][name] = entry
        if peak is not None:
            self.eff["peak_gpu_mem_gb"] = round(max(peak, self.eff.get("peak_gpu_mem_gb") or 0.0), 3)
        ms = entry["ms_per_query"]
        log(f"stage={name} n={n_items} computed={n_comp} time={dt:.1f}s (load {load:.1f}s) "
            f"ms/q={ms if ms is not None else '-'} peak={'%.2fGB' % peak if peak is not None else '-'}"
            + "".join(f" {k}={v}" for k, v in info.items() if not isinstance(v, (dict, list))))

    # --- stages ---------------------------------------------------------------------------
    def run_index(self):
        from cir.index import build_index, load_index
        p = self.paths
        if p.index.exists():
            ids, _ = load_index(p.index)
            if set(self.corpus_ids) <= set(ids):
                log(f"stage=index cached ({len(ids)} images) {p.index}")
                self._note_indexing()
                return
        with self.stage("index", len(self.corpus_ids)) as info:
            p.index.parent.mkdir(parents=True, exist_ok=True)
            stats = build_index(self.store(), self.encoder(), p.index,
                                batch_size=int(self.cfg["retriever"].get("batch_size", 64)))
            stats = {**stats, "model_id": p.ret_id, "gpu": gpu_name()}
            json.dump(stats, open(p.index_stats, "w", encoding="utf-8"), indent=1)
            info["n_images"] = stats.get("n", len(self.corpus_ids))
        self._note_indexing()

    def _note_indexing(self):
        p = self.paths
        if p.index_stats.exists():
            s = json.load(open(p.index_stats, encoding="utf-8"))
            n = s.get("n") or 0
            self.eff["offline_indexing"] = {
                "n_images": n, "seconds": s.get("seconds"), "peak_gpu_mem_gb": s.get("peak_mem_gb"),
                "ms_per_image": round(1000 * s["seconds"] / n, 2) if n and s.get("seconds") else None,
                "gpu": s.get("gpu"), "model_id": s.get("model_id")}

    def run_querygen(self):
        from cir.querygen import generate_descriptions
        p, v = self.paths, self.cfg["vlm"]
        done = read_descriptions(p.descriptions)
        todo = [q for q in self.queries if q.qid not in done]
        with self.stage("querygen", len(self.queries)) as info:
            if todo:
                p.descriptions.parent.mkdir(parents=True, exist_ok=True)
                generate_descriptions(self.vlm(), todo, self.store(), p.descriptions,
                                      batch_size=int(v.get("batch_size", 16)),
                                      max_new_tokens=int(v.get("max_new_tokens", 64)))
            info["n_computed"] = len(todo)

    def _text_emb(self, npy: Path, texts: dict[str, str], bs: int) -> np.ndarray:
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
        from cir.index import load_index
        from cir.retrieve import retrieve_chunked
        p, f = self.paths, self.cfg["fusion"]
        if not p.index.exists():
            raise SystemExit(f"missing index {p.index}: run --stages index first")
        descs = read_descriptions(p.descriptions)
        missing = [q for q in self.qids if q not in descs]
        if missing:
            raise SystemExit(f"{len(missing)} queries have no description in {p.descriptions}: run querygen first")
        ids, corpus = load_index(p.index)
        corpus = np.asarray(corpus, np.float32)
        tw, iw = float(f.get("text_weight", 1.0)), float(f.get("image_weight", 0.0))
        inw = float(f.get("instruction_weight", 0.0))
        bs = int(self.cfg["retriever"].get("text_batch_size", 128))
        K = stage1_k(self.cfg)
        with self.stage("retrieve", len(self.queries)) as info:
            T, n_new = self._text_emb(p.desc_emb, {q: descs[q] for q in self.qids}, bs)
            # instruction embeddings: needed when instr weight > 0; also cached whenever the encoder
            # is loaded anyway, so tune_fusion can grid instruction_weight
            I = None
            if inw > 0 or self._enc is not None:
                I, _ = self._text_emb(p.instr_emb, {q.qid: q.text for q in self.queries}, bs)
            # reference embeddings: from the index, for every query of the split (cheap)
            R_all = ref_embeddings(self.all_queries, ids, corpus)
            save_emb(p.ref_emb, {q.qid: R_all[i] for i, q in enumerate(self.all_queries)},
                     {q.qid: "|".join(q.ref_ids) for q in self.all_queries})
            R = R_all[: len(self.queries)]  # self.queries is a prefix of all_queries
            # YAML fusion.instruction_weight -> fuse_scores(instr_weight=...)
            weights = dict(text_weight=tw, image_weight=iw, instr_emb=I if inw > 0 else None, instr_weight=inw)
            top_ids, top_sc = retrieve_chunked(T, R, corpus, self.queries, ids, K, chunk=512, **weights)
            s1 = load_stage1(p.stage1)
            s1.update({"fusion": {"text_weight": tw, "image_weight": iw, "instruction_weight": inw}, "k": K})
            for r, qid in enumerate(self.qids):
                s1["results"][qid] = {"ids": list(top_ids[r]), "scores": [float(x) for x in top_sc[r]]}
            _, subsets = load_ground_truth(self.split)
            if subsets:
                s1["subset_rank"].update(subset_ranks(T, R, corpus, ids, self.queries, subsets, **weights))
            p.stage1.parent.mkdir(parents=True, exist_ok=True)
            json.dump(s1, open(p.stage1, "w", encoding="utf-8"))
            info["n_computed"] = len(self.queries)
            info["desc_encoded"] = n_new
            info["k"] = K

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
        with self.stage("rerank", len(self.queries)) as info:
            if todo:
                import inspect
                cands = [s1["results"][q.qid]["ids"][:top_k] for q in todo]
                p.rerank.parent.mkdir(parents=True, exist_ok=True)
                kw = {"batch_size": int(r.get("batch_size", 8))}
                # rerank.max_pixels (default 200704 = 256*28*28): smaller images for the many re-rank pairs
                if "max_pixels" in inspect.signature(rerank).parameters:
                    kw["max_pixels"] = int(r.get("max_pixels", 200704))
                elif r.get("max_pixels"):
                    log("note: cir.rerank.rerank() takes no max_pixels; rerank.max_pixels is ignored")
                rerank(self.vlm(), todo, cands, self.store(), p.rerank, **kw)
            info["n_computed"] = len(todo)
            info["top_k"] = top_k

    def _need_stage1(self) -> dict:
        s1 = load_stage1(self.paths.stage1)
        missing = [q for q in self.qids if q not in s1["results"]]
        if missing:
            raise SystemExit(f"{len(missing)} queries missing from {self.paths.stage1}: run --stages retrieve first")
        return s1

    def rankings(self) -> tuple[dict, dict, dict]:
        """(final ranking, stage-1 ranking, subset_rank)."""
        s1 = self._need_stage1()
        stage1_rank = {q: list(s1["results"][q]["ids"]) for q in self.qids}
        r = self.cfg["rerank"]
        if not r.get("enabled", False):
            return stage1_rank, stage1_rank, s1.get("subset_rank", {})
        from cir.rerank import combine
        rows = read_rerank(self.paths.rerank, self.paths.vlm_id)
        final, n_rr = final_ranking(s1, rows, self.qids, int(r.get("top_k", 20)), float(r.get("weight", 1.0)),
                                    combine)
        if n_rr < len(self.qids):
            log(f"warning: {len(self.qids) - n_rr}/{len(self.qids)} queries have no re-rank scores "
                f"in {self.paths.rerank}; they keep the stage-1 order")
        self.eff["n_reranked"] = n_rr
        return final, stage1_rank, s1.get("subset_rank", {})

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

        def score(ranked):
            m = evaluate(ranked, gt)
            if subsets:
                m.update(recall_subset_at_k(extend_for_subset(ranked, sub_rank), gt, subsets))
            return {k: round(v, 3) for k, v in m.items()}

        mf = score(final)
        n_rr = self.eff.get("n_reranked", 0) if final is not s1 else 0
        out = {"n_queries": len(gt), "n_reranked": n_rr, "final": mf}
        if n_rr:
            out["stage1"] = score(s1)
        json.dump(out, open(self.run_dir / "metrics.json", "w", encoding="utf-8"), indent=1)
        log(f"stage=eval n={len(gt)} -> {self.run_dir / 'metrics.json'}")
        keys = ["R@1", "R@5", "R@10", "R@50", "mAP@10", "Rsub@1"]
        log("metrics final: " + " ".join(f"{k}={mf[k]:.2f}" for k in keys if k in mf))
        if "stage1" in out:
            log("metrics stage1: " + " ".join(f"{k}={out['stage1'][k]:.2f}" for k in keys if k in out["stage1"]))

    def run_submit(self):
        from cir.submission import validate_submission, write_submission
        o = self.cfg["output"]
        fmt, k = o.get("format", "csv"), int(o.get("k", 50))
        final, _, _ = self.rankings()
        path = self.run_dir / ("submission.json" if fmt == "cirr_json" else "submission.csv")
        write_submission(final, path, fmt=fmt, k=k)
        problems = validate_submission(path, self.queries, self.corpus_ids, k=k)
        log(f"stage=submit wrote {path} ({len(final)} queries, k={k}, fmt={fmt}); "
            f"validation: {'OK' if not problems else f'{len(problems)} problems'}")
        for pr in problems[:20]:
            log(f"  problem: {pr}")
        self.eff["submission"] = {"path": str(path), "problems": len(problems)}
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
        json.dump(self.eff, open(self.run_dir / "efficiency.json", "w", encoding="utf-8"), indent=1)
        cfg_out = {"config": self.cfg, "stages": stages, "limit": args.limit, "run_name": args.run_name,
                   "config_path": str(args.config), "overrides": args.override, "cir_root": str(ROOT),
                   "cache": {k: str(v) for k, v in vars(self.paths).items() if isinstance(v, Path)}}
        json.dump(cfg_out, open(self.run_dir / "config.json", "w", encoding="utf-8"), indent=1)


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
