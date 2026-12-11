"""Target-description generation (HyDE-style query rewriting) with a small Qwen VLM.

The VLM sees the reference image(s) and the modification instruction and writes one short
caption of the TARGET image. The caption is later embedded by the SigLIP text tower.

`QwenVLM` is also reused by `cir.rerank` (one loaded model for both stages).
"""
from __future__ import annotations

import json
import re
import threading
import time
import warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterator, Sequence

from .data import ImageStore, Query

PROMPT_VERSIONS = ("v1", "v2")
DTYPES = {"bfloat16": "bfloat16", "bf16": "bfloat16", "float16": "float16", "fp16": "float16",
          "float32": "float32", "fp32": "float32"}


# --------------------------------------------------------------------------------------- model
class QwenVLM:
    """One loaded Qwen2-VL / Qwen3-VL instruct model plus its processor (left padding).

    `max_pixels` caps the visual tokens per image for query generation; `rerank_max_pixels`
    (default: same as `max_pixels`) is the cap used by `cir.rerank`, which sees more images
    per prompt and many more prompts. `rerank()` can also override it per call.
    `use_kernels=False` turns off transformers>=5's default hub-kernel patching (it needs triton,
    which is missing on Windows; it gains little for inference at batch sizes this small).
    """

    def __init__(self, model_id: str, dtype="bfloat16", device="cuda", max_pixels=401408,
                 min_pixels: int | None = None, attn_implementation: str = "sdpa",
                 rerank_max_pixels: int | None = None, use_kernels: bool = False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        self.device = device
        torch_dtype = getattr(torch, DTYPES.get(str(dtype), str(dtype))) if isinstance(dtype, str) else dtype
        self.max_pixels = int(max_pixels)
        self.min_pixels = int(min_pixels) if min_pixels else min(self.max_pixels, 32 * 32 * 4)
        self.rerank_max_pixels = int(rerank_max_pixels) if rerank_max_pixels else self.max_pixels

        self.processor = AutoProcessor.from_pretrained(
            model_id, size={"shortest_edge": self.min_pixels, "longest_edge": self.max_pixels})
        _set_pixel_budget(self.processor.image_processor, self.min_pixels, self.max_pixels)
        self.processor.tokenizer.padding_side = "left"
        if self.processor.tokenizer.pad_token_id is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch_dtype, device_map=device, attn_implementation=attn_implementation,
            use_kernels=use_kernels)
        self.model.eval()

    def num_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def free(self) -> None:
        """Drop the model and release GPU memory."""
        import gc

        import torch

        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- helpers shared by querygen and rerank
    def prepare(self, messages_list: list[list[dict]], images_list: list[list],
                max_pixels: int | None = None):
        """Chat-template a batch of conversations and run the processor on CPU (left padded).

        Thread-safe with respect to `tokenizer_lock` (the fast tokenizer must not be used from two
        threads at once), so batches can be prepared in a background thread.
        `max_pixels` overrides the per-image pixel cap for this call (default: `self.max_pixels`).
        """
        texts = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in messages_list]
        flat = [im for ims in images_list for im in ims]
        mx = int(max_pixels or self.max_pixels)
        size = {"shortest_edge": min(self.min_pixels, mx), "longest_edge": mx}
        with self.tokenizer_lock:
            inputs = self.processor(text=texts, images=flat or None, padding=True, return_tensors="pt",
                                    size=size)
        if "attention_mask" in inputs and not bool(inputs["attention_mask"][:, -1].all()):
            raise RuntimeError("expected left padding: the last position must be a real token")
        return inputs

    def encode(self, messages_list: list[list[dict]], images_list: list[list],
               max_pixels: int | None = None):
        """`prepare` + move to the model device."""
        return self.prepare(messages_list, images_list, max_pixels).to(self.model.device)

    @property
    def tokenizer_lock(self) -> threading.Lock:
        lock = getattr(self, "_tok_lock", None)
        if lock is None:
            lock = self._tok_lock = threading.Lock()
        return lock


def _set_pixel_budget(image_processor, min_pixels: int, max_pixels: int) -> None:
    """Make the image processor respect min/max pixels across transformers versions.

    Qwen2-VL processors historically used `min_pixels`/`max_pixels` attributes; newer
    (incl. Qwen3-VL) ones read `size={"shortest_edge": min, "longest_edge": max}`.
    """
    for name, val in (("min_pixels", min_pixels), ("max_pixels", max_pixels)):
        if hasattr(image_processor, name):
            setattr(image_processor, name, val)
    size = getattr(image_processor, "size", None)
    if isinstance(size, dict) and ("shortest_edge" in size or "longest_edge" in size):
        image_processor.size = {"shortest_edge": min_pixels, "longest_edge": max_pixels}
    elif hasattr(size, "shortest_edge"):  # SizeDict
        image_processor.size = {"shortest_edge": min_pixels, "longest_edge": max_pixels}


# --------------------------------------------------------------------------------------- prompt
QUERYGEN_PROMPT = (
    "You are given {ref_phrase} and an edit instruction.\n"
    "Edit instruction: \"{instruction}\"\n\n"
    "Imagine the target image: {ref_obj} after the edit is applied. Write ONE short caption "
    "(at most 30 words) of the target image. Mention the main objects, their count, colours "
    "and the setting. Keep everything the instruction does not change as in {ref_obj}. "
    "Output only the caption."
)


QUERYGEN_PROMPT_V2 = (
    "Edit instruction: \"{instruction}\"\n\n"
    "Write a caption of the target image: {target_phrase}. "
    "Describe only what the target image shows: the main objects with exact counts, colours, "
    "actions or poses, and the setting. Keep the framing, viewpoint and background of {ref_obj} "
    "unless the instruction changes them. Never mention removed, replaced or absent objects, the "
    "reference image or the edit itself (avoid words such as \"instead\", \"removed\", "
    "\"without\", \"no longer\"). Write one sentence of at most 30 words and output only the caption."
)

_SPECIAL_TOKEN_RE = re.compile(r"<\|[^<>|]{1,40}\|>")
_IMAGE_TOKENS = ("<|image_pad|>", "<|video_pad|>")


def sanitize_instruction(instruction: str, prompt_version: str = "v1") -> str:
    """Remove chat/vision control tokens from a user instruction.

    v1 removes only the image/video placeholder tokens (an instruction containing one makes the
    processor raise, so no v1 output that previously succeeded changes); v2 removes every
    `<|...|>` control token.
    """
    if prompt_version == "v1":
        for t in _IMAGE_TOKENS:
            instruction = instruction.replace(t, "")
        return instruction
    return _SPECIAL_TOKEN_RE.sub("", instruction)


def _check_version(prompt_version: str) -> None:
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError(f"unknown prompt_version {prompt_version!r}; expected one of {PROMPT_VERSIONS}")


def build_querygen_messages(instruction: str, n_refs: int, prompt_version: str = "v1") -> list[dict]:
    """Chat messages for one query; image entries are placeholders (images passed separately)."""
    if n_refs < 1:
        raise ValueError("a query needs at least one reference image")
    _check_version(prompt_version)
    instruction = sanitize_instruction(instruction, prompt_version)
    if prompt_version == "v2":
        return _querygen_messages_v2(instruction, n_refs)
    if n_refs == 1:
        ref_phrase, ref_obj = "a reference image", "the reference image"
    else:
        ref_phrase, ref_obj = f"{n_refs} reference images", "the reference images"
    text = QUERYGEN_PROMPT.format(ref_phrase=ref_phrase, ref_obj=ref_obj,
                                  instruction=instruction.strip())
    content: list[dict] = []
    if n_refs == 1:
        content.append({"type": "image"})
    else:  # label each image so "the first/second image" in the instruction binds correctly
        for i in range(n_refs):
            content.append({"type": "text", "text": f"Image {i + 1} (reference):"})
            content.append({"type": "image"})
    content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


def _querygen_messages_v2(instruction: str, n_refs: int) -> list[dict]:
    """v2: newline-delimited labels, positive-only description, keeps framing/viewpoint/background."""
    content: list[dict] = []
    if n_refs == 1:
        content.append({"type": "text", "text": "Reference image:\n"})
        content.append({"type": "image"})
        target_phrase, ref_obj = "the reference image after the edit is applied", "the reference image"
    else:
        for i in range(n_refs):
            content.append({"type": "text", "text": ("\n" if i else "") + f"Image {i + 1} (reference):\n"})
            content.append({"type": "image"})
        target_phrase = "the result of combining or editing the reference images as instructed"
        ref_obj = "the reference images"
    text = QUERYGEN_PROMPT_V2.format(instruction=instruction.strip(), target_phrase=target_phrase,
                                     ref_obj=ref_obj)
    content.append({"type": "text", "text": "\n" + text})
    return [{"role": "user", "content": content}]


_PREFIX_RE = re.compile(
    r"^\s*(?:\*\*)?\s*(?:target\s+image\s+)?(?:caption|description|target(?:\s+image)?|answer|output)"
    r"\s*(?:\*\*)?\s*[:\-]\s*(?:\*\*)?\s*", re.IGNORECASE)
_QUOTES = "\"'`“”‘’*"
MAX_CAPTION_WORDS = 45  # safety net: SigLIP2's text tower sees at most 64 tokens


def clean_caption(text: str, max_words: int = MAX_CAPTION_WORDS) -> str:
    """Strip prefixes like 'Caption:', surrounding quotes/markdown, keep the first paragraph,
    and truncate to `max_words` words."""
    t = text.strip()
    for _ in range(2):
        t = _PREFIX_RE.sub("", t).strip()
        t = t.strip(_QUOTES).strip()
    # keep the first non-empty line (the model sometimes adds an explanation after a blank line)
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    t = lines[0] if lines else ""
    t = _PREFIX_RE.sub("", t).strip().strip(_QUOTES).strip()
    words = t.split()
    if max_words and len(words) > max_words:
        words = words[:max_words]
    return " ".join(words)


_V2_LEAD_RE = re.compile(
    r"^(?:the\s+)?(?:target|edited|resulting|final)\s+image\s+(?:shows|depicts|features|contains|is)\s+",
    re.IGNORECASE)


def clean_caption_v2(text: str, fallback: str = "", max_words: int = MAX_CAPTION_WORDS) -> str:
    """v1 cleaning, plus: drop a leading 'The target image shows ...', and fall back to
    `fallback` (the instruction) instead of an empty caption."""
    t = clean_caption(text, max_words)
    t2 = _V2_LEAD_RE.sub("", t)
    if t2 != t and t2:
        t = t2[0].upper() + t2[1:]
    return t or " ".join(fallback.split()[:max_words])


# --------------------------------------------------------------------------------------- generation
def _prepare_batch(vlm: QwenVLM, queries: list[Query], store: ImageStore, prompt_version: str = "v1"):
    """CPU side of one batch: decode reference images, chat-template, run the processor."""
    msgs = [build_querygen_messages(q.text, len(q.ref_ids), prompt_version) for q in queries]
    imgs = [[store.get(r) for r in q.ref_ids] for q in queries]
    return vlm.prepare(msgs, imgs)


def _run_batch(vlm: QwenVLM, inputs, queries: list[Query], max_new_tokens: int,
               prompt_version: str = "v1") -> list[str]:
    """GPU side: greedy-decode one caption per query (one batched generate call)."""
    import torch

    inputs = inputs.to(vlm.model.device)
    with torch.inference_mode():
        out = vlm.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                                 temperature=None, top_p=None, top_k=None,
                                 pad_token_id=vlm.processor.tokenizer.pad_token_id)
    new = out[:, inputs["input_ids"].shape[1]:]  # left padding: prompt occupies the same width
    with vlm.tokenizer_lock:
        raw = vlm.processor.batch_decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if prompt_version == "v1":
        return [clean_caption(r) for r in raw]
    return [clean_caption_v2(r, fallback=q.text) for r, q in zip(raw, queries)]


def _generate_batch(vlm: QwenVLM, queries: list[Query], store: ImageStore,
                    max_new_tokens: int, prompt_version: str = "v1") -> list[str]:
    """Prepare + generate one batch synchronously (no prefetch)."""
    return _run_batch(vlm, _prepare_batch(vlm, queries, store, prompt_version), queries,
                      max_new_tokens, prompt_version)


def prefetch(fn: Callable, items: Sequence, enabled: bool = True) -> Iterator:
    """Yield fn(item) for each item, computing the next one in a background thread.

    Used to overlap CPU work (image decoding, resizing, tokenising) with the GPU; the results
    are exactly those of calling fn sequentially.
    """
    if not enabled or len(items) < 2:
        for it in items:
            yield fn(it)
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="cir-prefetch") as ex:
        fut = ex.submit(fn, items[0])
        for i in range(len(items)):
            res = fut.result()
            fut = ex.submit(fn, items[i + 1]) if i + 1 < len(items) else None
            try:
                yield res
            except GeneratorExit:
                if fut is not None:
                    fut.cancel()
                raise


class LRUImages:
    """Small LRU of decoded images in front of an ImageStore (references repeat across pairs)."""

    def __init__(self, store: ImageStore, capacity: int = 256):
        self.store, self.capacity = store, capacity
        self._d: OrderedDict = OrderedDict()

    def get(self, image_id: str):
        im = self._d.get(image_id)
        if im is not None:
            self._d.move_to_end(image_id)
            return im
        im = self.store.get(image_id)
        self._d[image_id] = im
        if len(self._d) > self.capacity:
            self._d.popitem(last=False)
        return im


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL cache of objects.

    Undecodable lines are skipped silently: they are what an interrupted write leaves behind
    (a truncated line, later newline-terminated by `open_append`). Valid JSON that is not an
    object is skipped with a warning.
    """
    path = Path(path)
    if not path.exists():
        return []
    rows, bad = [], []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict):
                rows.append(r)
            else:
                bad.append(i)
    if bad:
        warnings.warn(f"{path}: skipped {len(bad)} malformed (non-object) line(s), first at line {bad[0] + 1}")
    return rows


def row_matches(r: dict, model_id: str, prompt_version: str) -> bool:
    """A cached row counts only if written by this model (a missing "model" is a miss) with
    this prompt version (a missing "prompt_version" means v1)."""
    return r.get("model") == model_id and r.get("prompt_version", "v1") == prompt_version


def open_append(path: Path):
    """Open a JSONL cache for appending; first terminate a truncated last line (interrupted write)."""
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as fb:
            fb.seek(-1, 2)
            needs_nl = fb.read(1) != b"\n"
        if needs_nl:
            with open(path, "ab") as fb:
                fb.write(b"\n")
    return open(path, "a", encoding="utf-8")


class _Timer:
    """Wall-clock + CUDA peak memory for a stage; fills a caller-provided stats dict."""

    def __init__(self, stats: dict | None):
        self.stats = stats

    def __enter__(self):
        self.t0 = time.perf_counter()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
        return self

    def finish(self, n: int) -> None:
        if self.stats is None:
            return
        peak = 0.0
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        except ImportError:
            pass
        sec = time.perf_counter() - self.t0
        self.stats.update(seconds=sec, n=n, peak_mem_gb=peak,
                          seconds_per_query=(sec / n) if n else 0.0)

    def __exit__(self, *exc):
        return False


def generate_descriptions(vlm: QwenVLM, queries: list[Query], store: ImageStore,
                          cache_path: Path, batch_size=16, max_new_tokens=64,
                          stats: dict | None = None,
                          progress: Callable[[int, int], None] | None = None,
                          prompt_version: str = "v1", prefetch_batches: bool = True) -> dict[str, str]:
    """Return {qid: description} for all `queries`, generating only those not yet cached.

    Resumable: appends JSONL {"qid","description","model","prompt_version"} to `cache_path`
    after every batch. Cached rows from another model, without a "model" field, or from another
    prompt version (missing = "v1") are misses. `stats` (if given) receives
    {seconds, n, peak_mem_gb, seconds_per_query} for the newly generated queries only.
    `prompt_version`: "v1" (original prompt) or "v2" (see `QUERYGEN_PROMPT_V2`).
    `prefetch_batches`: prepare the next batch on CPU while the GPU generates (same outputs).
    """
    _check_version(prompt_version)
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, str] = {}
    n_bad = 0
    for r in read_jsonl(cache_path):
        if not row_matches(r, vlm.model_id, prompt_version):
            continue
        if isinstance(r.get("qid"), str) and isinstance(r.get("description"), str):
            done[r["qid"]] = r["description"]
        else:
            n_bad += 1
    if n_bad:
        warnings.warn(f"{cache_path}: ignored {n_bad} malformed description row(s)")

    seen = set()
    todo = []
    for q in queries:
        if q.qid not in done and q.qid not in seen:
            todo.append(q)
            seen.add(q.qid)

    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
    with _Timer(stats) as timer:
        if batches:
            with open_append(cache_path) as f:
                prepared = prefetch(lambda b: _prepare_batch(vlm, b, store, prompt_version), batches,
                                    enabled=prefetch_batches)
                n_done = 0
                for batch, inputs in zip(batches, prepared):
                    descs = _run_batch(vlm, inputs, batch, max_new_tokens, prompt_version)
                    for q, d in zip(batch, descs):
                        done[q.qid] = d
                        f.write(json.dumps({"qid": q.qid, "description": d, "model": vlm.model_id,
                                            "prompt_version": prompt_version}, ensure_ascii=False) + "\n")
                    f.flush()
                    n_done += len(batch)
                    if progress:
                        progress(n_done, len(todo))
        timer.finish(len(todo))
    return {q.qid: done[q.qid] for q in queries}
