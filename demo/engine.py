"""Simage retrieval engine (no Gradio): our CIRR pipeline packaged for interactive use.

    eng = build_engine(EngineConfig(mode="lite", gallery="cirr-val"))
    res = eng.search([pil_image_or_gallery_id, ...], "same dress but red", avoid=None, k=12)
    res.results  -> [Hit(rank, image_id, score, stage1_score, rerank_score)]
    res.timings  -> {"encode_query": ms, ..., "total": ms};  res.peak_mem_gib, res.caption, res.avoid

Score of gallery image g (every term is a cosine, z-normalised over the gallery, then weighted):

    stage1(g) = w_s * z(SigLIP block) + w_L * z(cos(BGE-VL-large(ref, edit), g)) + w_B * z(cos(BGE-VL-base(ref, edit), g))
                - lambda * sum_p z(cos(text(p), g))                  for every must-avoid phrase p (negation)
    SigLIP block = tw*cos(caption, g) + iw*cos(ref, g) + inw*cos(edit, g) + cw*cos(Combiner(ref, edit), g)

lite: no VLM, so tw = 0. full: Qwen2-VL-2B writes the target caption (HyDE, cir.querygen) and the yes/no re-ranker
(cir.rerank) re-scores the stage-1 top `rerank_k`: final = z(stage1) + rerank_weight * z(rerank) on that head
(cir.rerank.combine). Weights are those tuned on CIRR val (docs/EXPERIMENTS.md section 12-13); the lite mode keeps
them although it drops the caption term (untuned there).

Deep search (optional, --deep): Qwen3-VL-Reranker-2B (scripts/rerank_qwen3.py, the recipe of private
submission s03) re-scores the stage-1 top `deep_k`; final = z(stage1) + deep_weight * z(rerank) on that head,
deep_weight 1.0 as in s03. It replaces the Qwen2-VL yes/no re-rank when both are on (the HyDE caption stays).
The demo loads the reranker's full vocabulary: user text is open-ended, while the pruned vocabulary of s03 only
covers the PinPoint instructions.

Several reference images: BGE-VL embeds each (reference, edit) pair and averages the unit query embeddings (as
scripts/eval_retriever.encode_queries); SigLIP averages the reference image embeddings (run_pipeline.ref_embeddings).
The VLM sees all of them, labelled "Image 1 (reference):", "Image 2 (reference):".
Reference images taken from the gallery are never returned (CIRR rule; also right for multi-turn refinement).

Everything model-specific is injected (encoders, VLM, gallery), so tests run with tiny fakes.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEMO_CACHE = REPO / "demo" / "cache"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
SIGLIP2 = "google/siglip2-so400m-patch14-384"
VLM_ID = "Qwen/Qwen2-VL-2B-Instruct"

# block weights (siglip block, bge-vl-large, bge-vl-base) tuned on CIRR val, keyed by which BGE-VL are fine-tuned
BLOCK_WEIGHTS = {
    (True, True): (1.0, 1.25, 1.25),    # EXPERIMENTS section 13 (final system)
    (False, True): (1.0, 0.75, 1.75),   # section 12: zero-shot large + fine-tuned base
    (False, False): (1.0, 0.75, 1.0),   # scripts/write_fused.py: both zero-shot
    (True, False): (1.0, 1.25, 1.0),    # never tuned
}
SIGLIP_WEIGHTS = (1.0, 0.0, 3.0, 5.0)              # tw, iw, inw, cw with the trained Combiner (section 13)
SIGLIP_WEIGHTS_NO_COMBINER = (1.0, 0.3, 3.0, 0.0)  # configs/default.yaml image_weight; instr 3 as above (untuned)

# relevance feedback weights chosen by scripts/eval_feedback.py on the dev half of CIRR val, for a scorer whose term
# weights sum to 2 (Engine rescales them): beta for "more", gamma for "less" when both / only "less" marks are given
FB_BETA, FB_GAMMA, FB_GAMMA_ONLY = 1.0, 1.5, 0.5


# ----------------------------------------------------------------------------- negation parsing

_NEG_RE = re.compile(r"(?:\b(?:without|no|not|never|nor|minus|except)\b|n't\b)(?=\s)", re.IGNORECASE)
_SPAN_RE = re.compile(r"\s+([^.,;:!?()]+)")
_STOP = {"and", "or", "but", "with", "in", "on", "at", "to", "for", "from", "of", "that", "which", "while",
         "instead", "anymore", "any", "more", "longer", "so", "as", "than", "the", "then", "into", "near",
         "by", "is", "are", "and/or"}
_LEAD = {"a", "an", "the", "any", "have", "has", "had", "having", "be", "being", "is", "are", "was", "were",
         "include", "includes", "including", "contain", "contains", "show", "shows", "showing", "wear",
         "wearing", "wears", "with", "use", "using", "there", "anything", "longer", "more", "too", "so"}
_SKIP_PHRASES = {"change", "changes", "changed", "other", "difference", "different", "same", "only", "just",
                 "much", "visible", "need", "needed"}
MAX_NEG_WORDS = 3


def extract_negations(text: str) -> list[str]:
    """Must-avoid phrases from an edit: "without sleeves" -> "sleeves", "no logo and in blue" -> "logo",
    "doesn't have a hood" -> "hood", "not red" -> "red". At most 3 words each, stopping at punctuation or a
    function word; leading articles/verbs are dropped; duplicates removed (order kept).

    FROZEN: Codabench submissions (Sub #8-#10, s01, s02) and EXPERIMENTS section 19 were made with these exact rules.
    The app uses parse_constraints below."""
    out: list[str] = []
    text = text or ""
    for m in _NEG_RE.finditer(text):  # each trigger separately: "no grass and not red" -> grass, red
        span = _SPAN_RE.match(text, m.end())
        if span is None:
            continue
        words = span.group(1).split()
        while words and words[0].lower() in _LEAD:
            words = words[1:]
        kept = []
        for w in words:
            if w.lower() in _STOP or len(kept) >= MAX_NEG_WORDS:
                break
            kept.append(w)
        phrase = " ".join(kept).strip(" '\"").lower()
        if phrase and phrase.split()[0] not in _SKIP_PHRASES and phrase not in out:
            out.append(phrase)
    return out


_NEG_V2 = re.compile(r"(?:\b(?:without|no|not|never|nor|minus|except)\b|n't\b)\s+([^.,;:!?()]+)", re.IGNORECASE)
_TAIL = {"present", "visible", "showing", "shown", "appearing", "around", "anywhere", "anymore", "sight", "please", "at"}
_PRONOUNS = {"it", "it's", "its", "he", "she", "they", "this", "these", "those", "there", "just", "only"}
_QUANTIFIERS = {"all", "every", "everything", "both", "too", "very", "really", "quite", "exactly", "necessarily"}
_PAIRS = re.compile(r"\b(black) and (white)\b|\b(salt) and (pepper)\b", re.IGNORECASE)


def parse_constraints(text: str) -> list[str]:
    """Must-avoid phrases for the app. Like extract_negations, plus: alternatives are kept ("no chairs or tables" ->
    chairs, tables), fixed pairs stay whole ("not black and white"), trailing filler is dropped ("no people present"),
    and quantifier negation ("not all the same") is not read as a constraint."""
    out: list[str] = []
    text = _PAIRS.sub(lambda m: "_and_".join(g for g in m.groups() if g), text or "")
    for m in _NEG_V2.finditer(text):
        for n, part in enumerate(re.split(r"\s+(?:or|nor)\s+", m.group(1), flags=re.IGNORECASE)):
            words = part.split()
            while words and words[0].lower() in _LEAD:
                words = words[1:]
            if not words or words[0].lower() in _SKIP_PHRASES | _QUANTIFIERS:
                break
            kept, ended = [], False
            for w in words:
                if w.lower() in _STOP | _PRONOUNS | _TAIL or len(kept) >= MAX_NEG_WORDS:
                    ended = True
                    break
                kept.append(w)
            phrase = " ".join(kept).strip(" '\"").lower().replace("_and_", " and ")
            if phrase and phrase not in out:
                out.append(phrase)
            if ended:  # "no logo and in blue or green": the alternatives after a clause break are not negated
                break
    return out


def parse_avoid(avoid: str | Sequence[str] | None) -> list[str]:
    """"red, logo; stripes" or ["red", "logo"] -> ["red", "logo", "stripes"] (trimmed, deduplicated)."""
    if avoid is None:
        return []
    items = re.split(r"[,;\n]", avoid) if isinstance(avoid, str) else list(avoid)
    out: list[str] = []
    for it in items:
        it = " ".join(str(it).split()).lower()
        if it and it not in out:
            out.append(it)
    return out


# ----------------------------------------------------------------------------- maths

def l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def zscore(s: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """z-score of a 1-D score vector over the gallery (constant vector -> zeros)."""
    s = np.asarray(s, np.float32)
    return (s - s.mean()) / max(float(s.std()), eps)


# ----------------------------------------------------------------------------- gallery

class Gallery:
    """image id -> PIL image, with a stable cache key. `thumb(id)` returns what the UI displays."""

    def __init__(self, ids: list[str], loader: Callable[[str], "object"], key: str, name: str,
                 paths: dict[str, str] | None = None):
        if len(set(ids)) != len(ids):
            raise ValueError("gallery ids must be unique")
        self.ids, self._loader, self.key, self.name = list(ids), loader, key, name
        self.paths = paths or {}
        self.pos = {i: n for n, i in enumerate(self.ids)}

    def __len__(self) -> int:
        return len(self.ids)

    def get(self, image_id: str):
        return self._loader(image_id).convert("RGB")

    def thumb(self, image_id: str):
        return self.paths.get(image_id) or self.get(image_id)

    @classmethod
    def from_images(cls, images: dict[str, object], name: str = "memory") -> "Gallery":
        """In-memory gallery (tests)."""
        ids = list(images)
        key = name + "-" + hashlib.sha1("\n".join(ids).encode()).hexdigest()[:10]
        return cls(ids, lambda i: images[i], key, name)

    @classmethod
    def from_folder(cls, root: str | Path, limit: int | None = None) -> "Gallery":
        """Every image under `root` (recursive, sorted); id = relative path with forward slashes."""
        from PIL import Image
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            raise SystemExit(f"gallery folder not found: {root}")
        files = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file()
                       and not any(part.startswith(".") for part in p.relative_to(root).parts))  # skip .cache etc.
        if limit:
            files = files[:limit]
        if not files:
            raise SystemExit(f"no images under {root}")
        ids = [p.relative_to(root).as_posix() for p in files]
        paths = {i: str(p) for i, p in zip(ids, files)}
        h = hashlib.sha1((str(root) + "\n" + "\n".join(ids)).encode()).hexdigest()[:12]
        return cls(ids, lambda i: Image.open(paths[i]), f"folder-{root.name}-{h}", f"folder:{root}", paths)

    @classmethod
    def from_cirr_val(cls, limit: int | None = None) -> "Gallery":
        """The CIRR val gallery (Codabench public images.csv order) from the HF parquet store."""
        import io

        import pyarrow.parquet as pq
        from PIL import Image

        from cir.config import CODABENCH, DATA
        from cir.data import IMG_PREFIX, load_image_index
        wanted = [i for i, _ in load_image_index(CODABENCH / "public-inputs" / "images.csv")]
        if limit:
            wanted = wanted[:limit]
        shards = sorted((DATA / "hf" / "cirr_imgs" / "data").glob("val-*.parquet"))
        if not shards:
            raise SystemExit(f"no CIRR val parquet under {DATA / 'hf' / 'cirr_imgs' / 'data'} "
                             f"(run scripts/fetch_data.py or set CIR_ROOT)")
        want, blobs = set(wanted), {}
        for f in shards:
            for b in pq.ParquetFile(f).iter_batches(batch_size=256, columns=["id", "img"]):
                for rid, img in zip(b.column("id").to_pylist(), b.column("img").to_pylist()):
                    k = rid if rid.startswith(IMG_PREFIX) else IMG_PREFIX + rid
                    if k in want:
                        blobs[k] = img["bytes"] if isinstance(img, dict) else img
        ids = [i for i in wanted if i in blobs]
        if len(ids) < len(wanted):
            print(f"[engine] warning: {len(wanted) - len(ids)} CIRR val images missing from the parquet")
        key = "cirr-val" if not limit else f"cirr-val-first{limit}"
        return cls(ids, lambda i: Image.open(io.BytesIO(blobs[i])), key, "cirr-val")


def open_gallery(spec: str, limit: int | None = None) -> Gallery:
    """'cirr-val' or 'folder:PATH'."""
    if spec == "cirr-val":
        return Gallery.from_cirr_val(limit)
    if spec.startswith("folder:"):
        return Gallery.from_folder(spec[len("folder:"):], limit)
    raise SystemExit(f"unknown gallery {spec!r}: use cirr-val or folder:PATH")


# ----------------------------------------------------------------------------- gallery embeddings

def _read_npz(path: Path) -> tuple[list[str], np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return [str(x) for x in z["ids"]], z["emb"].astype(np.float32)


def _subset(ids: list[str], emb: np.ndarray, want: list[str]) -> np.ndarray | None:
    p = {i: n for n, i in enumerate(ids)}
    if any(i not in p for i in want):
        return None
    return emb[[p[i] for i in want]]


def gallery_embeddings(gallery: Gallery, enc_tag: str, encode_images: Callable[[list], np.ndarray],
                       pipeline_index: Path | None = None, settings: dict | None = None,
                       cache_dir: Path = DEMO_CACHE, batch: int = 32,
                       log: Callable[[str], None] = print) -> np.ndarray:
    """[N, D] unit gallery embeddings ordered like gallery.ids.

    Order of lookup: the pipeline's own index (`pipeline_index`, e.g. cache/<tag>/index_public.npz, used when it
    covers every gallery id and, if `settings` is given, its stats.json settings match), then
    `cache_dir/<gallery.key>/<enc_tag>.npz` (same settings check), else the images are encoded and saved there.
    """
    def settings_ok(stats: Path) -> bool:
        if settings is None:
            return True
        try:
            have = json.loads(stats.read_text(encoding="utf-8")).get("settings")
        except (OSError, ValueError):
            return False
        drop = lambda d: {k: v for k, v in (d or {}).items() if k != "dtype"}  # noqa: E731  (fp16 vs fp32: same)
        return isinstance(have, dict) and drop(have) == drop(settings)

    if pipeline_index is not None and Path(pipeline_index).exists():
        stats = Path(pipeline_index).with_name(Path(pipeline_index).name.replace(".npz", ".stats.json"))
        if settings is None or (stats.exists() and settings_ok(stats)):
            G = _subset(*_read_npz(pipeline_index), gallery.ids)
            if G is not None:
                log(f"{enc_tag}: gallery embeddings from {pipeline_index}")
                return l2n(G)
    out = Path(cache_dir) / gallery.key / f"{enc_tag}.npz"
    stats = out.with_suffix(".stats.json")
    if out.exists() and settings_ok(stats):
        G = _subset(*_read_npz(out), gallery.ids)
        if G is not None:
            log(f"{enc_tag}: gallery embeddings from {out}")
            return l2n(G)
    t0 = time.perf_counter()
    chunks = []
    for s in range(0, len(gallery), batch):
        chunks.append(np.asarray(encode_images([gallery.get(i) for i in gallery.ids[s:s + batch]]), np.float32))
        if len(gallery) > 4 * batch and (s // batch) % 20 == 0:
            log(f"{enc_tag}: encoded {min(s + batch, len(gallery))}/{len(gallery)} gallery images")
    G = l2n(np.concatenate(chunks)) if chunks else np.zeros((0, 1), np.float32)
    sec = time.perf_counter() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        np.savez(f, ids=np.array(gallery.ids, dtype=str), emb=G.astype(np.float16))
    stats.write_text(json.dumps({"settings": settings, "n": len(gallery), "seconds": round(sec, 2),
                                 "ms_per_image": round(1000 * sec / max(len(gallery), 1), 2),
                                 "gallery": gallery.name}, indent=1), encoding="utf-8")
    log(f"{enc_tag}: encoded {len(gallery)} images in {sec:.1f}s -> {out}")
    return l2n(G.astype(np.float16).astype(np.float32))  # same fp16 round trip as a reload


# ----------------------------------------------------------------------------- score terms

class BGETerm:
    """A BGE-VL composed-query encoder (encode_images, encode_queries(images, texts)) plus its gallery matrix."""

    def __init__(self, name: str, encoder, G: np.ndarray, weight: float):
        self.name, self.enc, self.G, self.weight = name, encoder, np.asarray(G, np.float32), float(weight)

    def query(self, refs: list, text: str) -> np.ndarray:
        q = np.asarray(self.enc.encode_queries(list(refs), [text] * len(refs)), np.float32)
        return l2n(l2n(q).mean(0, keepdims=True))[0]

    def text(self, phrases: list[str]) -> np.ndarray:
        return l2n(np.asarray(self.enc.encode_queries([None] * len(phrases), list(phrases)), np.float32))


class Qwen3EmbTerm:
    """Qwen3-VL-Embedding-2B (base or query-side LoRA) + its frozen base-model gallery matrix.
    Natively handles multi-image queries in a single forward pass."""

    def __init__(self, name: str, encoder, G: np.ndarray, weight: float):
        self.name, self.enc, self.G, self.weight = name, encoder, np.asarray(G, np.float32), float(weight)

    def query(self, refs: list, text: str) -> np.ndarray:
        # Qwen3VLEmbEncoder.encode_queries expects one entry per query (either an image or a list of images)
        ref_arg = list(refs) if len(refs) > 1 else refs[0]
        q = np.asarray(self.enc.encode_queries([ref_arg], [text]), np.float32)
        return l2n(q)[0]

    def text(self, phrases: list[str]) -> np.ndarray:
        q = np.asarray(self.enc.encode_queries([None] * len(phrases), list(phrases)),
                       np.float32)
        return l2n(q)


class SigLIPTerm:
    """SigLIP(2) towers (encode_images, encode_texts), optional trained Combiner, and the gallery matrix."""

    def __init__(self, encoder, G: np.ndarray, weight: float, sub_weights: tuple, combiner=None):
        self.name, self.enc, self.G, self.weight = "siglip", encoder, np.asarray(G, np.float32), float(weight)
        self.tw, self.iw, self.inw, self.cw = (float(x) for x in sub_weights)
        self.comb = combiner
        if self.comb is None:
            self.cw = 0.0

    def block(self, refs: list, text: str, caption: str | None) -> np.ndarray:
        """Raw SigLIP block score per gallery image (before the block's z-normalisation)."""
        S = np.zeros(len(self.G), np.float32)
        need_ref = self.iw or self.cw
        texts = [text] + ([caption] if caption and self.tw else [])
        T = l2n(np.asarray(self.enc.encode_texts(texts), np.float32))
        R = l2n(l2n(np.asarray(self.enc.encode_images(list(refs)), np.float32)).mean(0, keepdims=True)) \
            if need_ref else None
        if self.inw:
            S += self.inw * (self.G @ T[0])
        if caption and self.tw:
            S += self.tw * (self.G @ T[1])
        if self.iw:
            S += self.iw * (self.G @ R[0])
        if self.cw:
            q = l2n(np.asarray(self.comb.encode_queries(R, T[:1]), np.float32))[0]
            S += self.cw * (self.G @ q)
        return S

    def text(self, phrases: list[str]) -> np.ndarray:
        return l2n(np.asarray(self.enc.encode_texts(list(phrases)), np.float32))


# ----------------------------------------------------------------------------- VLM stage

class VLMStage:
    """HyDE caption + yes/no re-rank with one loaded cir.querygen.QwenVLM (same prompts as the pipeline)."""

    def __init__(self, vlm, prompt_version: str = "v1", max_new_tokens: int = 64,
                 rerank_max_pixels: int = 200704, batch: int = 8):
        self.vlm, self.pv, self.max_new_tokens = vlm, prompt_version, max_new_tokens
        self.rerank_max_pixels, self.batch = rerank_max_pixels, batch

    def caption(self, refs: list, text: str) -> str:
        from cir.data import Query
        from cir.querygen import _run_batch, build_querygen_messages
        q = Query("demo", text, [f"ref{i}" for i in range(len(refs))])
        inputs = self.vlm.prepare([build_querygen_messages(text, len(refs), self.pv)], [list(refs)])
        return _run_batch(self.vlm, inputs, [q], self.max_new_tokens, self.pv)[0]

    def rerank(self, refs: list, text: str, cands: list[str], gallery: Gallery) -> list[float]:
        from cir.data import Query
        from cir.rerank import _prepare_pairs, _score_inputs
        ref_ids = [f"__ref{i}" for i in range(len(refs))]
        local = dict(zip(ref_ids, refs))

        class _Store:
            def get(self, i):
                return local[i] if i in local else gallery.get(i)

        q = Query("demo", text, ref_ids)
        pairs = [(q, c) for c in cands]
        out: list[float] = []
        for s in range(0, len(pairs), self.batch):
            inputs = _prepare_pairs(self.vlm, pairs[s:s + self.batch], _Store(), self.rerank_max_pixels, self.pv)
            out += [float(x) for x in _score_inputs(self.vlm, inputs)]
        return out


class Qwen3RerankStage:
    """Deep search: a scripts/rerank_qwen3.Qwen3VLReranker scoring (refs + edit, candidate) pairs, `batch` at a time."""

    def __init__(self, reranker, batch: int = 10):
        self.rr, self.batch = reranker, batch

    def rerank(self, refs: list, text: str, cands: list[str], gallery: Gallery) -> list[float]:
        out: list[float] = []
        for s in range(0, len(cands), self.batch):
            chunk = [gallery.get(c) for c in cands[s:s + self.batch]]
            out += [float(x) for x in self.rr.score(self.rr.inputs(text, list(refs), chunk))]
        return out


# ----------------------------------------------------------------------------- engine

@dataclass
class Hit:
    rank: int
    image_id: str
    score: float                       # final score (fused, minus negation, plus re-rank in full mode)
    stage1_score: float
    rerank_score: float | None = None
    avoid_sim: float | None = None     # max cos(avoid phrase, image) over phrases (shown in the UI)


@dataclass
class SearchResult:
    results: list[Hit]
    timings: dict[str, float]          # ms per stage, plus "total"
    peak_mem_gib: dict[str, float] = field(default_factory=dict)
    caption: str | None = None
    avoid: list[str] = field(default_factory=list)
    mode: str = "lite"
    deep: bool = False
    more: list[str] = field(default_factory=list)   # relevance feedback used for this ranking
    less: list[str] = field(default_factory=list)

    def __iter__(self):                # `results, timings = engine.search(...)`
        return iter((self.results, self.timings))


class _Clock:
    """Per-stage wall time (CUDA-synchronised when torch+CUDA are present) and peak GPU memory."""

    def __init__(self, cuda: bool):
        self.cuda, self.ms, self.mem = cuda, {}, {}
        self._torch = None
        if cuda:
            import torch
            self._torch = torch

    def _sync(self):
        if self._torch is not None:
            self._torch.cuda.synchronize()

    def stage(self, name: str):
        clock = self

        class _S:
            def __enter__(self):
                clock._sync()
                if clock._torch is not None:
                    clock._torch.cuda.reset_peak_memory_stats()
                self.t0 = time.perf_counter()

            def __exit__(self, *exc):
                clock._sync()
                clock.ms[name] = clock.ms.get(name, 0.0) + 1000 * (time.perf_counter() - self.t0)
                if clock._torch is not None:
                    gib = clock._torch.cuda.max_memory_allocated() / 1024 ** 3
                    clock.mem[name] = max(clock.mem.get(name, 0.0), round(gib, 3))
                return False
        return _S()


class Engine:
    """Composed retrieval over one gallery. `terms` are BGETerm / SigLIPTerm; `vlm` a VLMStage (full mode)."""

    def __init__(self, gallery: Gallery, terms: list, vlm: VLMStage | None = None, neg_lambda: float = 0.5,
                 rerank_k: int = 20, rerank_weight: float = 0.5, cuda: bool = False, info: dict | None = None,
                 deep: Qwen3RerankStage | None = None, deep_k: int = 20, deep_weight: float = 1.0,
                 fb_beta: float = FB_BETA, fb_gamma: float = FB_GAMMA):
        if not terms:
            raise ValueError("the engine needs at least one score term")
        for t in terms:
            if len(t.G) != len(gallery):
                raise ValueError(f"{t.name}: {len(t.G)} gallery rows for {len(gallery)} images")
        self.gallery, self.terms, self.vlm = gallery, terms, vlm
        self.neg_lambda, self.rerank_k, self.rerank_weight = float(neg_lambda), int(rerank_k), float(rerank_weight)
        self.cuda = cuda
        self.info = info or {}
        self.deep, self.deep_k, self.deep_weight = deep, int(deep_k), float(deep_weight)
        self.fb_beta, self.fb_gamma = float(fb_beta), float(fb_gamma)

    @property
    def modes(self) -> list[str]:
        return ["lite", "full"] if self.vlm is not None else ["lite"]

    def _neg_term(self):
        """The text tower used for must-avoid phrases: SigLIP if present (best text-image alignment), else the
        first BGE-VL term."""
        for t in self.terms:
            if isinstance(t, SigLIPTerm):
                return t
        return self.terms[0]

    def affinity(self, image_id: str) -> np.ndarray:
        """Fused similarity of one gallery image to every other (z-scored; no model runs, only cached embeddings)."""
        j = self.gallery.pos[image_id]
        out = np.zeros(len(self.gallery), np.float32)
        for t in self.terms:
            s = t.G @ t.G[j]
            s[j] = (s.sum() - s[j]) / max(len(s) - 1, 1)  # the image itself must not dominate the statistics
            out += zscore(s)
        return zscore(out)

    def _resolve_refs(self, ref_images: Sequence) -> tuple[list, list[str]]:
        imgs, ids = [], []
        for r in ref_images:
            if r is None:
                continue
            if isinstance(r, str):
                if r not in self.gallery.pos:
                    raise KeyError(f"unknown gallery image {r!r}")
                imgs.append(self.gallery.get(r))
                ids.append(r)
            else:
                imgs.append(r.convert("RGB") if hasattr(r, "convert") else r)
        return imgs, ids

    def search(self, ref_images: Sequence, text: str, avoid: str | Sequence[str] | None = None, k: int = 12,
               mode: str = "lite", neg_lambda: float | None = None, exclude: Iterable[str] = (),
               deep: bool = False, more: Sequence[str] = (), less: Sequence[str] = ()) -> SearchResult:
        """Top-k gallery images for reference image(s) + an edit.

        ref_images: 1-2 items, each a PIL image or a gallery id (gallery ids are excluded from the results).
        avoid: must-avoid phrases (comma-separated string or list). None = auto-extract from `text`
            ("without X", "no X", "not X"); "" or [] = no negation.
        mode: "lite" (no VLM) or "full" (HyDE caption + VLM re-rank of the top `rerank_k`).
        exclude: further gallery ids never to return (e.g. earlier references in a session).
        more, less: gallery ids the user marked "more like this" / "less like this" (Rocchio feedback in score space:
            + fb_beta * mean affinity to `more` - fb_gamma * mean affinity to `less`; scripts/eval_feedback.py).
        deep: re-score the stage-1 top `deep_k` with Qwen3-VL-Reranker (needs the engine built with deep=...).
        """
        if mode not in ("lite", "full"):
            raise ValueError(f"mode must be lite or full, not {mode!r}")
        if mode == "full" and self.vlm is None:
            raise ValueError("full mode needs the VLM: build the engine with mode='full'")
        if deep and self.deep is None:
            raise ValueError("deep search needs the reranker: start the demo with --deep")
        text = " ".join((text or "").split())
        imgs, ref_ids = self._resolve_refs(ref_images)
        if not imgs:
            raise ValueError("give at least one reference image")
        if not text:
            text = "same"  # pure 'more like this'
        phrases = parse_constraints(text) if avoid is None else parse_avoid(avoid)
        lam = self.neg_lambda if neg_lambda is None else float(neg_lambda)
        clock = _Clock(self.cuda)
        t_all = time.perf_counter()

        caption = None
        if mode == "full":
            with clock.stage("vlm_caption"):
                caption = self.vlm.caption(imgs, text)

        with clock.stage("encode_query"):
            raw = []
            for t in self.terms:
                if isinstance(t, SigLIPTerm):
                    raw.append(t.block(imgs, text, caption))
                else:
                    raw.append(t.G @ t.query(imgs, text))
        with clock.stage("fuse"):
            S = np.zeros(len(self.gallery), np.float32)
            for t, s in zip(self.terms, raw):
                if t.weight:
                    S += t.weight * zscore(s)
        avoid_sim = None
        if phrases and lam:
            with clock.stage("negation"):
                nt = self._neg_term()
                C = nt.G @ nt.text(phrases).T                    # [N, P]
                for p in range(C.shape[1]):
                    S -= lam * zscore(C[:, p])
                avoid_sim = C.max(1)
        more, less = list(dict.fromkeys(more)), list(dict.fromkeys(less))
        if more or less:
            with clock.stage("feedback"):
                scale = sum(t.weight for t in self.terms) / 2.0
                gamma = self.fb_gamma if more else min(self.fb_gamma, FB_GAMMA_ONLY)
                if more:
                    S += scale * self.fb_beta * np.mean([self.affinity(i) for i in more], axis=0)
                if less:
                    S -= scale * gamma * np.mean([self.affinity(i) for i in less], axis=0)
        with clock.stage("rank"):
            for i in list(ref_ids) + list(exclude):
                j = self.gallery.pos.get(i)
                if j is not None:
                    S[j] = -np.inf
            n_valid = int(np.isfinite(S).sum())
            head = max(k, self.deep_k if deep else (self.rerank_k if mode == "full" else 0))
            head = min(head, n_valid)
            order = np.argsort(-S, kind="stable")[:head]
        stage1 = S[order].astype(np.float64)
        final = stage1.copy()
        rr = None
        if (deep or mode == "full") and len(order):
            stage_name, scorer, rk, w = (("deep_rerank", self.deep, self.deep_k, self.deep_weight) if deep else
                                         ("vlm_rerank", self.vlm, self.rerank_k, self.rerank_weight))
            r = min(rk, len(order))
            cands = [self.gallery.ids[j] for j in order[:r]]
            with clock.stage(stage_name):
                rr = np.asarray(scorer.rerank(imgs, text, cands, self.gallery), np.float64)
            from cir.rerank import combine
            final = combine(stage1[None, :], rr[None, :], w)[0]
            new = np.argsort(-final, kind="stable")
            order, stage1, final = order[new], stage1[new], final[new]
            rr = np.concatenate([rr, np.full(len(new) - r, np.nan)])[new]
        hits = []
        for n in range(min(k, len(order))):
            j = int(order[n])
            hits.append(Hit(rank=n + 1, image_id=self.gallery.ids[j], score=float(final[n]),
                            stage1_score=float(stage1[n]),
                            rerank_score=None if rr is None or np.isnan(rr[n]) else float(rr[n]),
                            avoid_sim=None if avoid_sim is None else float(avoid_sim[j])))
        timings = {k_: round(v, 2) for k_, v in clock.ms.items()}
        timings["total"] = round(1000 * (time.perf_counter() - t_all), 2)
        peak = dict(clock.mem)
        if peak:
            peak["max"] = max(peak.values())
        return SearchResult(hits, timings, peak, caption, phrases, mode, bool(deep), more, less)


# ----------------------------------------------------------------------------- real-model factory

@dataclass
class EngineConfig:
    mode: str = "lite"                      # lite | full (full also allows lite searches)
    gallery: str = "cirr-val"               # cirr-val | folder:PATH
    gallery_limit: int | None = None
    bge: tuple = ("large", "base")          # BGE-VL terms to load
    zero_shot: bool = False                 # force BAAI weights even if fine-tuned folders exist
    siglip: str | None = SIGLIP2            # None / "none" = no SigLIP term
    combiner: bool = True                   # use the trained Combiner if its checkpoint exists
    vlm_id: str = VLM_ID
    qwen3_emb: bool = False                 # load Qwen3-VL-Embedding-2B (LoRA if present, else zero-shot); no-VLM stack
    neg_lambda: float = 0.5
    rerank_k: int = 20
    rerank_weight: float = 0.5
    deep: bool = False                      # load Qwen3-VL-Reranker-2B for the "Deep search" toggle
    deep_k: int = 20
    deep_weight: float = 1.0                # s03
    device: str | None = None
    cache_dir: str = str(DEMO_CACHE)
    batch: int = 32


def _log(msg: str):
    print(f"[engine] {msg}", flush=True)


def build_engine(cfg: EngineConfig, log: Callable[[str], None] = _log) -> Engine:
    """Load the encoders (and the VLM in full mode), the gallery and its embeddings."""
    import torch

    from cir.config import CACHE
    import eval_retriever as er
    from run_pipeline import tag

    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.startswith("cuda") and torch.cuda.is_available()
    t0 = time.perf_counter()
    gallery = open_gallery(cfg.gallery, cfg.gallery_limit)
    log(f"gallery {gallery.name}: {len(gallery)} images ({time.perf_counter() - t0:.1f}s)")
    use_index = cfg.gallery == "cirr-val"  # the pipeline caches only cover the CIRR val (public) corpus
    info: dict = {"device": device, "gallery": gallery.name, "n_gallery": len(gallery), "params": {}}

    bge_loaded: dict[str, tuple] = {}
    for size in cfg.bge:
        ft = f"bge-vl-{size}-ft"
        ft_dir = er.FINETUNED / f"bge-vl-{size}-cirr"
        name = ft if (not cfg.zero_shot and (ft_dir / "model.safetensors").exists()) else f"bge-vl-{size}"
        if name != ft and not cfg.zero_shot:
            log(f"no fine-tuned weights at {ft_dir}: using zero-shot {er.MODELS[name][0]}")
        t = time.perf_counter()
        enc = er.BGEVLEncoder(er.MODELS[name][0], device, dtype="float16")
        settings = dict(enc.settings)
        if name in er.LOCAL_MODELS:
            settings.update(model_id=name, weights=er.weights_fingerprint(er.MODELS[name][0]))
        log(f"loaded {name} ({time.perf_counter() - t:.1f}s, {enc.num_params() / 1e6:.0f}M params)")
        G = gallery_embeddings(gallery, name, lambda ims, e=enc: e.encode_images(ims, cfg.batch),
                               CACHE / er.cache_tag(name) / "index_public.npz" if use_index else None,
                               settings, Path(cfg.cache_dir), cfg.batch, log)
        bge_loaded[size] = (name, enc, G)
        info["params"][name] = enc.num_params()

    ft_flags = (bge_loaded.get("large", ("",))[0].endswith("-ft"), bge_loaded.get("base", ("",))[0].endswith("-ft"))
    w_s, w_l, w_b = BLOCK_WEIGHTS[ft_flags]
    q3_loaded = None
    if cfg.qwen3_emb:
        q3_base_id = er.MODELS["qwen3-vl-emb-2b"][0]
        q3_adapter = er.FINETUNED / "qwen3-vl-emb-2b-lora"
        has_ft = (not cfg.zero_shot) and (q3_adapter / er.ADAPTER_FILE).exists()
        q3_name = "qwen3-vl-emb-2b-ft" if has_ft else "qwen3-vl-emb-2b"
        t = time.time() if False else time.perf_counter()
        q3_enc = er.Qwen3VLEmbEncoder(q3_base_id, device)
        if has_ft:
            q3_enc.attach_adapter(str(q3_adapter))
        else:
            log(f"no Qwen3-Emb LoRA at {q3_adapter}: using zero-shot {q3_base_id}")
        q3_params = q3_enc.num_params()
        log(f"loaded {q3_name} ({time.perf_counter() - t:.1f}s, {q3_params / 1e9:.3f}B params)")
        q3_G = gallery_embeddings(
            gallery, tag(q3_base_id), lambda ims, e=q3_enc: e.encode_images(ims, min(cfg.batch, 16)),
            CACHE / tag(q3_base_id) / "index_public.npz" if use_index else None,
            None, Path(cfg.cache_dir), min(cfg.batch, 16), log,
        )
        # Sub #10 (LoRA llm-s1200, best: 0.7558) and Sub #6 (zero-shot) both use 1 / 1.5 / 1.5 / 1.5
        w_s, w_l, w_b, w_q3 = (1.0, 1.5, 1.5, 1.5)
        q3_loaded = (q3_name, q3_enc, q3_G, w_q3)
        info["params"][q3_name] = q3_params

    terms: list = []
    siglip_id = None if (cfg.siglip in (None, "", "none")) else cfg.siglip
    if siglip_id:
        from cir.index import SigLIPEncoder
        t = time.perf_counter()
        senc = SigLIPEncoder(siglip_id, device=device, dtype=torch.float16 if cuda else torch.float32)
        log(f"loaded {siglip_id} ({time.perf_counter() - t:.1f}s, {senc.num_params() / 1e6:.0f}M params)")
        info["params"][siglip_id] = senc.num_params()
        comb = None
        ck = CACHE / "combiner" / tag(siglip_id) / "combiner.pt"
        if cfg.combiner and ck.exists():
            from cir.combiner import Combiner
            comb = Combiner.load(ck, device)
            info["params"]["combiner"] = comb.count_params()
            log(f"loaded Combiner {ck}")
        elif cfg.combiner:
            log(f"no Combiner checkpoint at {ck}: SigLIP block uses the reference-image term instead")
        sub = SIGLIP_WEIGHTS if comb is not None else SIGLIP_WEIGHTS_NO_COMBINER
        G = gallery_embeddings(gallery, tag(siglip_id), lambda ims: senc.encode_images(ims, cfg.batch),
                               CACHE / tag(siglip_id) / "index_public.npz" if use_index else None,
                               None, Path(cfg.cache_dir), cfg.batch, log)
        terms.append(SigLIPTerm(senc, G, w_s, sub, comb))
    for size, w in (("large", w_l), ("base", w_b)):
        if size in bge_loaded:
            name, enc, G = bge_loaded[size]
            terms.append(BGETerm(name, enc, G, w))
    if q3_loaded is not None:
        q3_name, q3_enc, q3_G, w_q3 = q3_loaded
        terms.append(Qwen3EmbTerm(q3_name, q3_enc, q3_G, w_q3))

    vlm = None
    if cfg.mode == "full":
        from cir.querygen import QwenVLM
        t = time.perf_counter()
        q = QwenVLM(cfg.vlm_id, dtype="bfloat16" if cuda else "float32", device=device, max_pixels=401408,
                    rerank_max_pixels=200704)
        info["params"][cfg.vlm_id] = q.num_params()
        log(f"loaded {cfg.vlm_id} ({time.perf_counter() - t:.1f}s, {q.num_params() / 1e9:.2f}B params)")
        vlm = VLMStage(q)
    deep = None
    if cfg.deep:
        import rerank_qwen3 as rq
        t = time.perf_counter()
        rr = rq.Qwen3VLReranker(device=device)
        info["params"][rq.MODEL_ID] = rr.num_params()
        log(f"loaded {rq.MODEL_ID} ({time.perf_counter() - t:.1f}s, {rr.num_params() / 1e9:.2f}B params)")
        deep = Qwen3RerankStage(rr)
    info["weights"] = {t.name: t.weight for t in terms}
    info["total_params"] = int(sum(info["params"].values()))
    if cuda:
        info["gpu"] = torch.cuda.get_device_name(0)
        info["resident_gib"] = round(torch.cuda.memory_allocated() / 1024 ** 3, 3)
    log(f"ready in {time.perf_counter() - t0:.1f}s; terms {info['weights']}; "
        f"{info['total_params'] / 1e9:.3f}B params")
    return Engine(gallery, terms, vlm, cfg.neg_lambda, cfg.rerank_k, cfg.rerank_weight, cuda=cuda, info=info,
                  deep=deep, deep_k=cfg.deep_k, deep_weight=cfg.deep_weight)


__all__ = ["Engine", "EngineConfig", "SearchResult", "Hit", "Gallery", "BGETerm", "Qwen3EmbTerm", "SigLIPTerm",
           "VLMStage", "Qwen3RerankStage", "build_engine", "open_gallery", "gallery_embeddings", "extract_negations",
           "parse_constraints", "parse_avoid",
           "zscore"]
