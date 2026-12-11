"""Target-description generation (HyDE-style query rewriting) with a small Qwen VLM.

The VLM sees the reference image(s) and the modification instruction and writes one short
caption of the TARGET image. The caption is later embedded by the SigLIP text tower.

`QwenVLM` is also reused by `cir.rerank` (one loaded model for both stages).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable

from .data import ImageStore, Query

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
    def encode(self, messages_list: list[list[dict]], images_list: list[list],
               max_pixels: int | None = None):
        """Chat-template a batch of conversations and run the processor (left padded, on device).

        `max_pixels` overrides the per-image pixel cap for this call (default: `self.max_pixels`).
        """
        texts = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in messages_list]
        flat = [im for ims in images_list for im in ims]
        mx = int(max_pixels or self.max_pixels)
        size = {"shortest_edge": min(self.min_pixels, mx), "longest_edge": mx}
        inputs = self.processor(text=texts, images=flat or None, padding=True, return_tensors="pt",
                                size=size)
        return inputs.to(self.model.device)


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


def build_querygen_messages(instruction: str, n_refs: int) -> list[dict]:
    """Chat messages for one query; image entries are placeholders (images passed separately)."""
    if n_refs < 1:
        raise ValueError("a query needs at least one reference image")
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


# --------------------------------------------------------------------------------------- generation
def _generate_batch(vlm: QwenVLM, queries: list[Query], store: ImageStore,
                    max_new_tokens: int) -> list[str]:
    """Greedy-decode one caption per query (one batched generate call)."""
    import torch

    msgs = [build_querygen_messages(q.text, len(q.ref_ids)) for q in queries]
    imgs = [[store.get(r) for r in q.ref_ids] for q in queries]
    inputs = vlm.encode(msgs, imgs)
    with torch.inference_mode():
        out = vlm.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                                 temperature=None, top_p=None, top_k=None,
                                 pad_token_id=vlm.processor.tokenizer.pad_token_id)
    new = out[:, inputs["input_ids"].shape[1]:]  # left padding: prompt occupies the same width
    raw = vlm.processor.batch_decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return [clean_caption(r) for r in raw]


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL cache, ignoring a truncated last line (from an interrupted write)."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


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
                          progress: Callable[[int, int], None] | None = None) -> dict[str, str]:
    """Return {qid: description} for all `queries`, generating only those not yet cached.

    Resumable: appends JSONL {"qid","description","model"} to `cache_path` after every batch.
    Cached rows written by a different model id are ignored. `stats` (if given) receives
    {seconds, n, peak_mem_gb, seconds_per_query} for the newly generated queries only.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, str] = {}
    for r in read_jsonl(cache_path):
        if r.get("model", vlm.model_id) == vlm.model_id and "qid" in r:
            done[r["qid"]] = r["description"]

    seen = set()
    todo = []
    for q in queries:
        if q.qid not in done and q.qid not in seen:
            todo.append(q)
            seen.add(q.qid)

    with _Timer(stats) as timer, open_append(cache_path) as f:
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            descs = _generate_batch(vlm, batch, store, max_new_tokens)
            for q, d in zip(batch, descs):
                done[q.qid] = d
                f.write(json.dumps({"qid": q.qid, "description": d, "model": vlm.model_id},
                                   ensure_ascii=False) + "\n")
            f.flush()
            if progress:
                progress(min(i + batch_size, len(todo)), len(todo))
        timer.finish(len(todo))
    return {q.qid: done[q.qid] for q in queries}
