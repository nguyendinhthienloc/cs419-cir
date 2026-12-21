"""Zero-shot evaluation of composed-query embedding models on CIRR val (Codabench public split).

Each model embeds a COMPOSED query (reference image + instruction) and every gallery image into one space;
the score is the cosine. The embeddings are cached so scripts/fuse_extra.py can add them as score terms
to the main SigLIP2 fusion.

    python scripts/eval_retriever.py --model bge-vl-base [--limit N] [--batch B] [--device cuda]

Models (all loaded with the NATIVE transformers classes; no remote code runs):
  bge-vl-base   BAAI/BGE-VL-base   (0.15B, MIT)  CLIP ViT-B/16 trained on MegaPairs (no CIRR data)
  bge-vl-large  BAAI/BGE-VL-large  (0.43B, MIT)  CLIP ViT-L/14
      query = normalize(text_features(instruction) + image_features(reference)), gallery = image_features,
      exactly as the card's remote `encode(images=, text=)` (modeling_MMRet_CLIP.encode_multimodal).
      The remote code itself fails on transformers 5.x (text position_ids buffer -> IndexError), but the
      checkpoint is a plain CLIPModel, so transformers.CLIPModel loads it with no missing/unexpected keys.
  bge-vl-base-ft / bge-vl-large-ft   the same models FINE-TUNED on CIRR train by scripts/finetune_bgevl.py,
      loaded from $CIR_ROOT/cache/finetuned/bge-vl-{base,large}-cirr/; caches under cache/<name>/, settings
      carry a fingerprint of the weights; outputs under outputs/ft-<name>/.
  gme-2b        Alibaba-NLP/gme-Qwen2-VL-2B-Instruct (2.21B, Apache-2.0)
      Re-implements the card's gme_inference.GmeQwen2VL on transformers' Qwen2VLForConditionalGeneration
      (the card says its remote code breaks on transformers >= 4.52): chat prompt
      "<|im_start|>system\\n{instruction}<|im_end|>\\n<|im_start|>user\\n<image>{text}<|im_end|>\\n
      <|im_start|>assistant\\n<|endoftext|>", right padding, image features spliced into the token
      embeddings, decoder run with plain sequential position ids (as the remote code does: it calls the
      text decoder directly, so no M-RoPE deltas), last-token pooling, L2 norm. Image budget
      min/max 256/1280 visual tokens (the card's defaults). Query instruction = the GME paper appendix
      CIRR instruction; gallery images use the default "You are a helpful assistant." (is_query=False).
      NOTE: GME's training data includes M-BEIR, which contains CIRR train, so GME is not zero-shot on CIRR.
  qwen3-vl-emb-2b  Qwen/Qwen3-VL-Embedding-2B (2.13B, Apache-2.0, arXiv 2601.04720)
      The card's scripts/qwen3_vl_embedding.Qwen3VLEmbedder re-done on transformers'
      Qwen3VLForConditionalGeneration (its .model = Qwen3VLModel is exactly what the card's remote wrapper
      wraps; lm_head is tied and unused). Chat prompt "<|im_start|>system\n{instruction}<|im_end|>\n
      <|im_start|>user\n<image>...{text}<|im_end|>\n<|im_start|>assistant\n" (the repo's chat template,
      add_generation_prompt=True; an instruction gets a trailing "." unless it ends in punctuation), images
      first, right padding, full forward (M-RoPE + DeepStack), last-token pooling, L2 norm, 2048-d.
      Images: qwen_vl_utils-style smart_resize to multiples of 32 within [min, max] pixels, and the same
      budget passed to every processor call (size={shortest_edge, longest_edge}). Default max 320 visual
      tokens = 327,680 px (the card allows 1800 tokens; --max-image-tokens to change). Query instruction =
      the one the official MMEB-V2 eval uses for CIRR (ziyjiang/MMEB_Test_Instruct qry_inst); gallery
      images use the card's default "Represent the user's input." (the eval leaves tgt_inst unused).
      Several reference images go into ONE prompt, interleaved (Qwen3-VL is natively multi-image;
      --multi-ref mean gives the per-image-then-mean behaviour of the other models).
      NOTE: CIRR train is in MMEB-train, which the Qwen3-VL-Embedding training data probably includes, so
      this is not strictly zero-shot on CIRR either.
  qwen3-vl-emb-2b-ft  the same model with a query-side LoRA adapter (scripts/finetune_qwen3emb.py) loaded with
      peft from $CIR_ROOT/cache/finetuned/qwen3-vl-emb-2b-lora/. The adapter is used for QUERIES only; gallery
      images are encoded by the BASE model (adapter disabled), so the gallery cache is the base model's
      index_public.npz, copied byte for byte into cache/qwen3-vl-emb-2b-ft/ (encoded only if the base cache is
      missing, and then written to the base folder too). Settings carry the adapter's fingerprint (query side).

Queries with 2+ reference images (PinPoint; CIRR has none): one fused embedding per reference image with the
same instruction, then the mean, re-normalised (qwen3-vl-emb-2b: all images in one prompt, see above).
Queries with no reference image use a text-only embedding.

Caches (under $CIR_ROOT/cache/<model tag>/, tag = model id with "/" -> "__", as run_pipeline):
  index_public.npz            {ids: str[N], emb: float16[N, D]}   (cir.index format)
  index_public.stats.json     {model_id, settings, n, seconds, ms_per_image, peak_mem_gb}
  cq_emb_public.npy           float32 [Q, D] composed-query embeddings (rows in qid order of the sidecar)
  cq_emb_public.meta.json     {"qids": [...], "texts": [instruction per qid], "settings": {...}}
                              (same sidecar as run_pipeline.load_emb, plus "settings")
Both caches are reused when the settings match; query rows are resumable (only missing/stale qids are encoded).

Outputs: $CIR_ROOT/outputs/zs-<model>[-limitN]/metrics.json, efficiency.json.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

if os.name == "nt":  # local dev box: keep model weights off the (full) system drive
    os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent.parent / "cache" / "hf"))

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_pipeline import (CODABENCH, DATA, CACHE, IMAGE_ROOT, OUTPUTS, HF_SPLITS, SPLIT_DIRS, gpu_name,  # noqa: E402
                          load_emb, load_ground_truth, read_json, tag, write_json)
from cir.data import ImageStore, Query, load_image_index, load_queries  # noqa: E402
from cir.metrics import evaluate  # noqa: E402
from cir.retrieve import mask_references, topk  # noqa: E402

GIB = 1024 ** 3
GME_CIRR_INSTRUCTION = ("Retrieve a day-to-day image that aligns with the modification instructions "
                        "of the provided image.")
GME_DEFAULT_INSTRUCTION = "You are a helpful assistant."
# Qwen3-VL-Embedding: the official MMEB-V2 eval's CIRR query instruction (qry_inst minus "<|image_1|>\n");
# documents get the card's default system prompt.
QWEN3_CIRR_INSTRUCTION = "Given an image, find a similar everyday image with the described changes:"
QWEN3_DEFAULT_INSTRUCTION = "Represent the user's input."
QUERY_ONLY_SETTINGS = ("instruction", "multi_ref", "adapter", "adapter_weights")  # settings that do not change gallery embeddings
FINETUNED = CACHE / "finetuned"  # scripts/finetune_bgevl.py writes its best model here
MODELS = {  # name -> (model id or local dir, backend, default batch)
    "bge-vl-base": ("BAAI/BGE-VL-base", "bge", 64),
    "bge-vl-large": ("BAAI/BGE-VL-large", "bge", 64),
    "gme-2b": ("Alibaba-NLP/gme-Qwen2-VL-2B-Instruct", "gme", 8),
    "qwen3-vl-emb-2b": ("Qwen/Qwen3-VL-Embedding-2B", "qwen3", 4),
    # BGE-VL fine-tuned on CIRR train (NOT zero-shot); caches go to cache/<name>/ (see cache_tag)
    "bge-vl-base-ft": (str(FINETUNED / "bge-vl-base-cirr"), "bge", 64),
    "bge-vl-large-ft": (str(FINETUNED / "bge-vl-large-cirr"), "bge", 64),
    # Qwen3-VL-Embedding-2B + query-side LoRA (scripts/finetune_qwen3emb.py); the path is the ADAPTER dir
    "qwen3-vl-emb-2b-ft": (str(FINETUNED / "qwen3-vl-emb-2b-lora"), "qwen3", 4),
}
LOCAL_MODELS = {"bge-vl-base-ft", "bge-vl-large-ft", "qwen3-vl-emb-2b-ft"}
# adapter models: name -> base model name; the gallery is the base model's (adapter disabled)
ADAPTER_BASE = {"qwen3-vl-emb-2b-ft": "qwen3-vl-emb-2b"}
ADAPTER_FILE = "adapter_model.safetensors"
# visual-token budget per backend: (min, max); 1 visual token = (2 * patch)^2 pixels after the 2x2 merge
IMAGE_TOKENS = {"gme": (256, 1280), "qwen3": (4, 320)}
TOKEN_PIXELS = {"gme": 28 * 28, "qwen3": 32 * 32}


def cache_tag(name: str) -> str:
    """Cache folder under $CIR_ROOT/cache: tag(hub id) for hub models, the name itself for local fine-tunes
    (fuse_extra.EXTRA_IDS maps those names to themselves, so both resolve to the same folder)."""
    return name if name in LOCAL_MODELS else tag(MODELS[name][0])


def weights_fingerprint(model_dir: str | Path, fname: str = "model.safetensors") -> str:
    """Size + sha1 of the first/last 8 MiB of the weights file: a retrained model invalidates the caches."""
    import hashlib
    f = Path(model_dir) / fname
    if not f.exists():
        raise SystemExit(f"no fine-tuned {fname} at {model_dir} "
                         f"(run scripts/finetune_{'qwen3emb' if 'adapter' in fname else 'bgevl'}.py first)")
    size, h, chunk = f.stat().st_size, hashlib.sha1(), 8 << 20
    with open(f, "rb") as fh:
        h.update(fh.read(chunk))
        if size > chunk:
            fh.seek(max(chunk, size - chunk))
            h.update(fh.read(chunk))
    return f"{size}-{h.hexdigest()[:16]}"


def log(msg: str):
    print(f"[eval_retriever] {msg}", flush=True)


def _l2(x) -> np.ndarray:
    x = x.float()
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return x.cpu().numpy().astype(np.float32)


def _feat(out):
    """get_*_features returns a tensor in transformers 4.x and an output object in 5.x."""
    import torch
    if isinstance(out, torch.Tensor):
        return out
    pooled = getattr(out, "pooler_output", None)
    return pooled if pooled is not None else out[0]


def _resolve_device(device: str | None) -> str:
    import torch
    if device:
        return "cpu" if device.startswith("cuda") and not torch.cuda.is_available() else device
    return "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- encoders

class BGEVLEncoder:
    """BGE-VL-CLIP (base/large) via transformers.CLIPModel; fused query = norm(text_feat + image_feat)."""

    def __init__(self, model_id: str, device: str, dtype: str = "float16"):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.model_id = model_id
        self.device = torch.device(device)
        self.dtype = torch.float32 if self.device.type == "cpu" else getattr(torch, dtype)
        self.processor = CLIPProcessor.from_pretrained(model_id)
        model, info = CLIPModel.from_pretrained(model_id, dtype=self.dtype, output_loading_info=True)
        bad = list(info.get("missing_keys", [])) + list(info.get("unexpected_keys", []))
        if bad:
            raise RuntimeError(f"{model_id}: checkpoint does not match CLIPModel ({bad[:5]})")
        self.model = model.to(self.device).eval()
        self.max_len = int(getattr(self.model.config.text_config, "max_position_embeddings", 77))
        self.settings = {"model_id": model_id, "fusion": "norm(text+image)", "dtype": str(self.dtype),
                         "max_text_len": self.max_len}

    @property
    def dim(self) -> int:
        return int(self.model.config.projection_dim)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def _img(self, images):
        px = self.processor(images=[im.convert("RGB") for im in images], return_tensors="pt")["pixel_values"]
        return _feat(self.model.get_image_features(pixel_values=px.to(self.device, self.dtype))).float()

    def _txt(self, texts):
        t = self.processor(text=list(texts), return_tensors="pt", padding=True, truncation=True,
                           max_length=self.max_len)
        return _feat(self.model.get_text_features(input_ids=t["input_ids"].to(self.device),
                                                  attention_mask=t["attention_mask"].to(self.device))).float()

    def encode_images(self, images, batch_size: int = 64) -> np.ndarray:
        import torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(images), batch_size):
                out.append(_l2(self._img(images[i:i + batch_size])))
        return np.concatenate(out) if out else np.zeros((0, self.dim), np.float32)

    def encode_queries(self, images: list, texts: list[str]) -> np.ndarray:
        """One batch. images[i] may be None (text-only query)."""
        import torch
        with torch.inference_mode():
            emb = self._txt(texts)
            idx = [i for i, im in enumerate(images) if im is not None]
            if idx:
                emb[idx] = emb[idx] + self._img([images[i] for i in idx])
        return _l2(emb)


def _round(x: float, f: int, fn) -> int:
    return int(fn(x / f) * f)


def gme_fetch_resize(image, min_pixels=4 * 28 * 28, max_pixels=16384 * 28 * 28, factor=28):
    """gme_inference.fetch_image: RGB + smart_resize to multiples of 28 (before the processor's own budget)."""
    image = image.convert("RGB")
    w, h = image.size
    hb, wb = max(factor, _round(h, factor, round)), max(factor, _round(w, factor, round))
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = _round(h / beta, factor, math.floor), _round(w / beta, factor, math.floor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = _round(h * beta, factor, math.ceil), _round(w * beta, factor, math.ceil)
    return image if (wb, hb) == (w, h) else image.resize((wb, hb))  # PIL default filter, as the card


class GMEEncoder:
    """gme-Qwen2-VL-2B-Instruct on the native Qwen2-VL classes (see the module docstring)."""

    def __init__(self, model_id: str, device: str, dtype: str = "bfloat16", min_image_tokens: int = 256,
                 max_image_tokens: int = 1280, max_length: int = 1800, instruction: str = GME_CIRR_INSTRUCTION,
                 attn_implementation: str = "sdpa"):
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        self.model_id = model_id
        self.device = torch.device(device)
        self.dtype = torch.float32 if self.device.type == "cpu" else getattr(torch, dtype)
        self.min_pixels, self.max_pixels = min_image_tokens * 28 * 28, max_image_tokens * 28 * 28
        # min_pixels/max_pixels kwargs, as the card. (transformers 5.x: a `size=` kwarg or setting
        # image_processor.size afterwards is ignored by the processor's __call__.)
        self.processor = AutoProcessor.from_pretrained(model_id, min_pixels=self.min_pixels,
                                                       max_pixels=self.max_pixels)
        self.processor.tokenizer.padding_side = "right"
        self._check_pixel_budget(max_image_tokens)
        model, info = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id, dtype=self.dtype, attn_implementation=attn_implementation, output_loading_info=True)
        missing = [k for k in info.get("missing_keys", []) if "lm_head" not in k]  # lm_head is tied / unused
        if missing:
            raise RuntimeError(f"{model_id}: missing weights {missing[:5]}")
        self.model = model.to(self.device).eval()
        self.image_token_id = int(self.model.config.image_token_id)
        self.max_length = max_length
        self.instruction = instruction
        self.settings = {"model_id": model_id, "dtype": str(self.dtype), "min_image_tokens": min_image_tokens,
                         "max_image_tokens": max_image_tokens, "max_length": max_length,
                         "instruction": instruction, "pooling": "last-token", "positions": "sequential"}

    def _check_pixel_budget(self, max_tokens: int):
        from PIL import Image
        big = Image.new("RGB", (2400, 1800))
        thw = self.processor(text=["<|vision_start|><|image_pad|><|vision_end|>"], images=[big],
                             return_tensors="pt")["image_grid_thw"][0]
        n = int(thw.prod()) // 4  # 2x2 spatial merge
        if n > max_tokens:
            raise RuntimeError(f"processor ignores max_pixels: {n} visual tokens > {max_tokens}")

    @property
    def dim(self) -> int:
        cfg = self.model.config
        return int(getattr(getattr(cfg, "text_config", cfg), "hidden_size"))

    def num_params(self) -> int:
        # the encoder never uses lm_head (tied to embed_tokens, so parameters() counts it once)
        return sum(p.numel() for p in self.model.parameters())

    def _embed(self, texts: list, images: list, instruction: str):
        import torch
        msgs, imgs = [], []
        for t, im in zip(texts, images):
            s = ""
            if im is not None:
                s += "<|vision_start|><|image_pad|><|vision_end|>"
                imgs.append(gme_fetch_resize(im))
            if t is not None:
                s += t
            msgs.append(f"<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n{s}<|im_end|>\n"
                        f"<|im_start|>assistant\n<|endoftext|>")
        if imgs and len(imgs) != len(msgs):  # the processor needs a consistent batch: split it
            has = [i for i, im in enumerate(images) if im is not None]
            no = [i for i, im in enumerate(images) if im is None]
            out = torch.empty((len(msgs), self.dim))
            out[has] = self._embed([texts[i] for i in has], [images[i] for i in has], instruction)
            out[no] = self._embed([texts[i] for i in no], [None] * len(no), instruction)
            return out
        enc = self.processor(text=msgs, images=imgs or None, padding=True, truncation=True,
                             max_length=self.max_length, return_tensors="pt")
        ids = enc["input_ids"].to(self.device)
        am = enc["attention_mask"].to(self.device)
        core = self.model.model  # Qwen2VLModel: .visual + .language_model
        lm = core.language_model
        embeds = lm.get_input_embeddings()(ids)
        if imgs:
            px = enc["pixel_values"].to(self.device, self.dtype)
            thw = enc["image_grid_thw"].to(self.device)
            feats = core.get_image_features(pixel_values=px, image_grid_thw=thw)
            pooled = feats.pooler_output if hasattr(feats, "pooler_output") else feats
            img = torch.cat(list(pooled), 0) if isinstance(pooled, (list, tuple)) else pooled
            mask = ids == self.image_token_id
            if int(mask.sum()) != img.shape[0]:
                raise RuntimeError(f"{int(mask.sum())} image tokens vs {img.shape[0]} image features "
                                   f"(truncated by max_length={self.max_length}?)")
            embeds = embeds.clone()
            embeds[mask] = img.to(embeds.dtype)
        # position_ids=None -> sequential positions, like gme_inference (it calls the decoder directly)
        hid = lm(inputs_embeds=embeds, attention_mask=am, use_cache=False).last_hidden_state
        last = am.sum(1) - 1  # right padding: last real token (<|endoftext|>)
        if bool((am[:, -1] == 1).all()):
            last = torch.full_like(last, am.shape[1] - 1)
        e = hid[torch.arange(hid.shape[0], device=hid.device), last].float()
        return torch.nn.functional.normalize(e, dim=-1).cpu()

    def encode_images(self, images, batch_size: int = 8) -> np.ndarray:
        import torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(images), batch_size):
                b = images[i:i + batch_size]
                out.append(self._embed([None] * len(b), list(b), GME_DEFAULT_INSTRUCTION).numpy())
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, self.dim), np.float32)

    def encode_queries(self, images: list, texts: list[str]) -> np.ndarray:
        import torch
        with torch.inference_mode():
            return self._embed(list(texts), list(images), self.instruction).numpy().astype(np.float32)


def _punct(instruction: str) -> str:
    """Qwen3VLEmbedder.format_model_input: strip, and end the instruction with '.' unless it ends in punctuation."""
    import unicodedata
    s = (instruction or "").strip()
    return s + "." if s and not unicodedata.category(s[-1]).startswith("P") else s


def qwen3_prompt(text: str | None, n_images: int, instruction: str) -> str:
    """The Qwen3-VL-Embedding chat template (add_generation_prompt=True): system = instruction, user = images
    then text ("NULL" when there is neither)."""
    user = "<|vision_start|><|image_pad|><|vision_end|>" * n_images + (text or "")
    if not user:
        user = "NULL"
    return (f"<|im_start|>system\n{_punct(instruction)}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def last_token_pool(hidden, attention_mask):
    """Hidden state at each row's last attended position (Qwen3VLEmbedder._pooling_last; any padding side)."""
    import torch
    col = attention_mask.shape[1] - attention_mask.flip(dims=[1]).argmax(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), col]


class Qwen3VLEmbEncoder:
    """Qwen3-VL-Embedding-2B on the native Qwen3-VL classes (see the module docstring)."""

    multi_image = True  # encode_queries passes a list of reference images per query

    def __init__(self, model_id: str, device: str, dtype: str = "bfloat16", min_image_tokens: int = 4,
                 max_image_tokens: int = 320, max_length: int = 8192, instruction: str = QWEN3_CIRR_INSTRUCTION,
                 attn_implementation: str = "sdpa", multi_ref: str = "interleave", load_model: bool = True,
                 adapter: str | None = None):
        import torch
        from transformers import AutoProcessor
        self.model_id = model_id
        self.device = torch.device(device)
        self.dtype = torch.float32 if self.device.type == "cpu" else getattr(torch, dtype)
        self.min_pixels = min_image_tokens * TOKEN_PIXELS["qwen3"]
        self.max_pixels = max_image_tokens * TOKEN_PIXELS["qwen3"]
        self.processor = AutoProcessor.from_pretrained(model_id, padding_side="right")
        self.processor.tokenizer.padding_side = "right"
        self.max_length = max_length
        self.instruction = instruction
        self.multi_image = multi_ref == "interleave"
        self._check_pixel_budget(max_image_tokens)
        self.model = None
        if load_model:
            from transformers import Qwen3VLForConditionalGeneration
            model, info = Qwen3VLForConditionalGeneration.from_pretrained(
                model_id, dtype=self.dtype, attn_implementation=attn_implementation, output_loading_info=True)
            missing = [k for k in info.get("missing_keys", []) if "lm_head" not in k]  # tied / unused
            if missing:
                raise RuntimeError(f"{model_id}: missing weights {missing[:5]}")
            self.model = model.to(self.device).eval()
        self.peft = None
        if adapter:
            self.attach_adapter(adapter)
        self.settings = {"model_id": model_id, "dtype": str(self.dtype), "min_image_tokens": min_image_tokens,
                         "max_image_tokens": max_image_tokens, "max_length": max_length,
                         "instruction": instruction, "gallery_instruction": QWEN3_DEFAULT_INSTRUCTION,
                         "pooling": "last-token", "positions": "mrope", "multi_ref": multi_ref}

    def attach_adapter(self, adapter_dir: str):
        """Load a peft LoRA adapter into self.model IN PLACE (self.model keeps its type, so _forward is unchanged);
        self.peft is the PeftModel wrapper, used to switch the adapter off for gallery images."""
        from peft import PeftModel
        self.peft = PeftModel.from_pretrained(self.model, adapter_dir, is_trainable=False).eval()

    def prune_vocab(self, keep: list[int]):
        """Drop unused token-embedding rows in place (cir.vocab_prune); outputs stay identical for kept ids."""
        from cir.vocab_prune import qwen3vl_prune
        base = self.model.model
        self.pruner = qwen3vl_prune(base, keep)
        self.settings["vocab_kept"] = self.pruner.n_keep
        return self.pruner

    def gallery_mode(self):
        """Context in which the BASE model runs (adapter disabled): gallery images always use the base model."""
        import contextlib
        p = getattr(self, "peft", None)
        return p.disable_adapter() if p is not None else contextlib.nullcontext()

    def _size(self) -> dict:
        return {"shortest_edge": self.min_pixels, "longest_edge": self.max_pixels}

    def _resize(self, image):
        """qwen_vl_utils.fetch_image (image_patch_size=16 -> factor 32), as the card's process_vision_info."""
        return gme_fetch_resize(image, self.min_pixels, self.max_pixels, factor=32)

    def _check_pixel_budget(self, max_tokens: int):
        """Start-up check: a large image must come out at <= max_tokens visual tokens along the real path."""
        from PIL import Image
        enc = self._inputs([None], [[Image.new("RGB", (2400, 1800))]], QWEN3_DEFAULT_INSTRUCTION)
        thw = enc["image_grid_thw"][0]
        n = int(thw.prod()) // 4  # 2x2 spatial merge
        n_pad = int((enc["input_ids"] == self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum())
        if n > max_tokens or n_pad != n:
            raise RuntimeError(f"pixel budget not applied: {n} visual tokens ({n_pad} pads), max {max_tokens}")
        self.check_tokens = n

    def _inputs(self, texts: list, image_lists: list, instruction: str):
        prompts = [qwen3_prompt(t, len(ims), instruction) for t, ims in zip(texts, image_lists)]
        flat = [self._resize(im) for ims in image_lists for im in ims]
        return self.processor(text=prompts, images=flat or None, size=self._size(), padding=True,
                              truncation=True, max_length=self.max_length, return_tensors="pt")

    @property
    def dim(self) -> int:
        cfg = self.model.config
        return int(getattr(getattr(cfg, "text_config", cfg), "hidden_size"))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())  # lm_head tied: counted once

    def batch_inputs(self, texts: list, image_lists: list, instruction: str) -> dict:
        """Processor inputs for one batch (CPU tensors; safe to build in DataLoader workers)."""
        enc = self._inputs(texts, image_lists, instruction)
        n_img = sum(len(ims) for ims in image_lists)
        if n_img and int(enc["image_grid_thw"].shape[0]) != n_img:
            raise RuntimeError(f"{n_img} images but {enc['image_grid_thw'].shape[0]} image grids")
        return dict(enc)

    def forward(self, enc: dict):
        """L2-normalised float32 embeddings [B, D] on the device, WITH autograd if enabled (the training path)."""
        import torch
        enc = {k: (v.to(self.device, self.dtype) if k == "pixel_values" else v.to(self.device))
               for k, v in enc.items()}
        if getattr(self, "pruner", None) is not None:
            enc["input_ids"] = self.pruner.remap(enc["input_ids"])
        hid = self.model.model(**enc, use_cache=False).last_hidden_state
        e = last_token_pool(hid, enc["attention_mask"]).float()
        return torch.nn.functional.normalize(e, dim=-1)

    def _embed(self, texts: list, image_lists: list, instruction: str):
        return self.forward(self.batch_inputs(texts, image_lists, instruction)).cpu()

    def encode_images(self, images, batch_size: int = 4) -> np.ndarray:
        import torch
        out = []
        with torch.inference_mode(), self.gallery_mode():
            for i in range(0, len(images), batch_size):
                b = images[i:i + batch_size]
                out.append(self._embed([None] * len(b), [[im] for im in b], QWEN3_DEFAULT_INSTRUCTION).numpy())
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, self.dim), np.float32)

    def encode_queries(self, images: list, texts: list[str]) -> np.ndarray:
        """images[i]: None, one image, or a list of images (all go into the prompt, in order)."""
        import torch
        lists = [[] if im is None else (list(im) if isinstance(im, (list, tuple)) else [im]) for im in images]
        with torch.inference_mode():
            return self._embed(list(texts), lists, self.instruction).numpy().astype(np.float32)


def image_budget(backend: str, a) -> tuple[int, int]:
    lo, hi = IMAGE_TOKENS[backend]
    return (getattr(a, "min_image_tokens", None) or lo, getattr(a, "max_image_tokens", None) or hi)


def load_encoder(name: str, device: str, a) -> object:
    model_id, backend, _ = MODELS[name]
    adapter = model_id if name in ADAPTER_BASE else None
    if adapter:
        model_id = MODELS[ADAPTER_BASE[name]][0]
    if backend == "bge":
        enc = BGEVLEncoder(model_id, device, dtype=a.dtype or "float16")
    elif backend == "qwen3":
        lo, hi = image_budget(backend, a)
        enc = Qwen3VLEmbEncoder(model_id, device, dtype=a.dtype or "bfloat16", min_image_tokens=lo,
                                max_image_tokens=hi, instruction=a.instruction or QWEN3_CIRR_INSTRUCTION,
                                attn_implementation=a.attn, multi_ref=getattr(a, "multi_ref", None) or "interleave",
                                adapter=adapter)
        log(f"pixel budget {enc.min_pixels}-{enc.max_pixels} px; a 2400x1800 image -> {enc.check_tokens} "
            f"visual tokens")
    else:
        lo, hi = image_budget(backend, a)
        enc = GMEEncoder(model_id, device, dtype=a.dtype or "bfloat16", min_image_tokens=lo,
                         max_image_tokens=hi, instruction=a.instruction or GME_CIRR_INSTRUCTION,
                         attn_implementation=a.attn)
    if adapter:  # base model id (shared gallery) + the adapter's name and fingerprint (query side only)
        enc.settings.update(adapter=name, adapter_weights=weights_fingerprint(adapter, ADAPTER_FILE))
    elif name in LOCAL_MODELS:  # machine-independent id + a fingerprint of the fine-tuned weights
        enc.settings.update(model_id=name, weights=weights_fingerprint(model_id))
    want = settings_for(name, device, a)
    if enc.settings != want:  # keeps the no-model cache check (settings_for) honest
        raise RuntimeError(f"encoder settings {enc.settings} != expected {want}")
    return enc


def settings_for(name: str, device: str, a) -> dict:
    """The settings an encoder will report, computed without loading it (cache validity check)."""
    if name in ADAPTER_BASE:
        s = settings_for(ADAPTER_BASE[name], device, a)
        s.update(adapter=name, adapter_weights=weights_fingerprint(MODELS[name][0], ADAPTER_FILE))
        return s
    model_id, backend, _ = MODELS[name]
    cpu = not device.startswith("cuda")
    if backend == "bge":
        dt = "float32" if cpu else (a.dtype or "float16")
        s = {"model_id": model_id, "fusion": "norm(text+image)", "dtype": f"torch.{dt}", "max_text_len": 77}
        if name in LOCAL_MODELS:
            s.update(model_id=name, weights=weights_fingerprint(model_id))
        return s
    dt = "float32" if cpu else (a.dtype or "bfloat16")
    lo, hi = image_budget(backend, a)
    if backend == "qwen3":
        return {"model_id": model_id, "dtype": f"torch.{dt}", "min_image_tokens": lo, "max_image_tokens": hi,
                "max_length": 8192, "instruction": a.instruction or QWEN3_CIRR_INSTRUCTION,
                "gallery_instruction": QWEN3_DEFAULT_INSTRUCTION, "pooling": "last-token", "positions": "mrope",
                "multi_ref": getattr(a, "multi_ref", None) or "interleave"}
    return {"model_id": model_id, "dtype": f"torch.{dt}", "min_image_tokens": lo,
            "max_image_tokens": hi, "max_length": 1800,
            "instruction": a.instruction or GME_CIRR_INSTRUCTION, "pooling": "last-token",
            "positions": "sequential"}


# ----------------------------------------------------------------------------- caching

class Cuda:
    """Peak-memory and timing helper that is a no-op on CPU."""

    def __init__(self, device: str):
        import torch
        self.torch = torch
        self.on = device.startswith("cuda") and torch.cuda.is_available()

    def reset(self):
        if self.on:
            self.torch.cuda.synchronize()
            self.torch.cuda.reset_peak_memory_stats()

    def sync(self):
        if self.on:
            self.torch.cuda.synchronize()

    def peak_gib(self) -> float | None:
        return round(self.torch.cuda.max_memory_allocated() / GIB, 3) if self.on else None


def index_settings(settings: dict) -> dict:
    """Settings that change gallery embeddings (the query instruction does not; gallery images use the model's
    default instruction: settings["gallery_instruction"] if given, else GME's)."""
    s = {k: v for k, v in settings.items() if k not in QUERY_ONLY_SETTINGS}
    if "instruction" in settings and "gallery_instruction" not in settings:
        s["gallery_instruction"] = GME_DEFAULT_INSTRUCTION
    return s


def cached_index_ok(path: Path, stats_path: Path, corpus_ids: list[str], settings: dict | None) -> bool:
    if not path.exists() or not stats_path.exists():
        return False
    st = read_json(stats_path, {}) or {}
    if settings is not None and st.get("settings") != settings:
        return False
    with np.load(path, allow_pickle=False) as z:
        have = set(str(x) for x in z["ids"])
    return all(i in have for i in corpus_ids)


def load_gallery(path: Path, corpus_ids: list[str]) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        ids, emb = [str(x) for x in z["ids"]], z["emb"].astype(np.float32)
    pos = {i: n for n, i in enumerate(ids)}
    return emb[[pos[i] for i in corpus_ids]]


def save_cq(npy: Path, rows: dict[str, np.ndarray], texts: dict[str, str], settings: dict,
            refs: dict[str, str]):
    """run_pipeline.save_emb format plus "settings" and "refs" (reference ids per row) in the sidecar."""
    npy.parent.mkdir(parents=True, exist_ok=True)
    qids = list(rows)
    tmp = npy.with_name(npy.stem + ".tmp.npy")
    np.save(tmp, np.stack([rows[q] for q in qids]).astype(np.float32))
    os.replace(tmp, npy)
    write_json(npy.with_suffix(".meta.json"),
               {"qids": qids, "texts": [texts.get(q, "") for q in qids], "settings": settings,
                "refs": [refs.get(q, "") for q in qids]}, indent=None)


def encode_queries(enc, queries: list[Query], store: ImageStore, batch: int) -> dict[str, np.ndarray]:
    """{qid: L2 embedding}; one fused embedding per (query, reference) pair, mean over references. Encoders with
    multi_image=True get one entry per query with the list of all its reference images instead."""
    multi = bool(getattr(enc, "multi_image", False))
    pairs = []  # (query index, image id / tuple of ids / None, text)
    for qi, q in enumerate(queries):
        if multi:
            pairs.append((qi, tuple(q.ref_ids) or None, q.text))
            continue
        for r in (q.ref_ids or [None]):
            pairs.append((qi, r, q.text))
    acc = np.zeros((len(queries), enc.dim), np.float32)
    from tqdm import tqdm

    def load(r):
        if r is None:
            return None
        return [store.get(x) for x in r] if isinstance(r, tuple) else store.get(r)
    for i in tqdm(range(0, len(pairs), batch), desc="queries", unit="batch"):
        b = pairs[i:i + batch]
        ims = [load(r) for _, r, _ in b]
        e = enc.encode_queries(ims, [t for _, _, t in b])
        for (qi, _, _), row in zip(b, e):
            acc[qi] += row
    acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    return {q.qid: acc[n] for n, q in enumerate(queries)}


# ----------------------------------------------------------------------------- scoring

def rank_with_subsets(Q: np.ndarray, G: np.ndarray, queries: list[Query], corpus_ids: list[str],
                      subsets: dict | None, k: int = 50, chunk: int = 1024) -> dict[str, list[str]]:
    """Cosine top-k (references masked) + the remaining subset members in score order (for Rsub)."""
    pos = {c: j for j, c in enumerate(corpus_ids)}
    ranked = {}
    for s in range(0, len(queries), chunk):
        qs = queries[s:s + chunk]
        S = Q[s:s + chunk] @ G.T
        mask_references(S, qs, corpus_ids)
        ids, _ = topk(S, corpus_ids, k)
        for r, (q, top) in enumerate(zip(qs, ids)):
            out = list(top)
            if subsets and q.qid in subsets:
                seen = set(out)
                mem = [pos[m] for m in subsets[q.qid] if m in pos and m not in seen]
                mem.sort(key=lambda j: (-S[r, j], j))
                out += [corpus_ids[j] for j in mem]
            ranked[q.qid] = out
    return ranked


# ----------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--split", default="public", choices=["public", "private"])
    ap.add_argument("--image-root", default=None,
                    help="image folder (default: $CIR_IMAGE_ROOT, else HF parquet, else $CIR_ROOT/data/images)")
    ap.add_argument("--limit", type=int, default=None, help="first N queries (the gallery is always full)")
    ap.add_argument("--batch", type=int, default=None, help="batch size (default: 64 BGE-VL, 8 GME, 4 Qwen3-VL)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None, help="float16 (BGE default) | bfloat16 (GME/Qwen3 default) | float32")
    ap.add_argument("--instruction", default=None,
                    help="query instruction (default: GME paper's CIRR one / MMEB-V2's CIRR one for Qwen3)")
    ap.add_argument("--min-image-tokens", type=int, default=None,
                    help="visual-token budget, min (default: GME 256 as its card, Qwen3 4 as its card)")
    ap.add_argument("--max-image-tokens", type=int, default=None,
                    help="visual-token budget, max (default: GME 1280 as its card; Qwen3 320 = 327,680 px)")
    ap.add_argument("--multi-ref", default=None, choices=["interleave", "mean"],
                    help="Qwen3: 2+ reference images in one prompt (default) or one embedding each, then the mean")
    ap.add_argument("--attn", default="sdpa", help="GME/Qwen3 attn_implementation (sdpa | flash_attention_2 | eager)")
    ap.add_argument("--max-gallery", type=int, default=None,
                    help="smoke test only: encode just the first N gallery images (no cache written)")
    a = ap.parse_args(argv)

    model_id, _, default_batch = MODELS[a.model]
    batch = a.batch or default_batch
    device = _resolve_device(a.device)
    split_dir = CODABENCH / SPLIT_DIRS[a.split]
    images_csv = split_dir / "images.csv"
    all_queries = load_queries(split_dir / "queries.csv")
    queries = all_queries[:a.limit] if a.limit else all_queries
    corpus_ids = [i for i, _ in load_image_index(images_csv)]
    gt, subsets = load_ground_truth(a.split)
    cdir = CACHE / cache_tag(a.model)
    idx_path, idx_stats = cdir / f"index_{a.split}.npz", cdir / f"index_{a.split}.stats.json"
    cq_path = cdir / f"cq_emb_{a.split}.npy"
    run_dir = OUTPUTS / (("ft-" if a.model in LOCAL_MODELS else "zs-") + a.model
                         + (f"-{a.split}" if a.split != "public" else "") + (f"-limit{a.limit}" if a.limit else ""))
    eff = read_json(run_dir / "efficiency.json", {}) or {}
    cuda = Cuda(device)

    store = None
    def get_store():
        nonlocal store
        if store is None:
            shards = sorted((DATA / "hf" / "cirr_imgs" / "data").glob(f"{HF_SPLITS[a.split]}-*.parquet")) if a.split in HF_SPLITS else []
            if a.image_root or IMAGE_ROOT:
                store = ImageStore.from_folder(a.image_root or IMAGE_ROOT, images_csv)
            elif shards:
                store = ImageStore.from_parquet(shards, images_csv)
            elif (DATA / "images").exists():
                store = ImageStore.from_folder(DATA / "images", images_csv)
            else:
                raise SystemExit(f"no images under {DATA / 'hf' / 'cirr_imgs'} (run scripts/fetch_data.py)")
        return store

    enc, load_s, params = None, None, None
    def get_enc():
        nonlocal enc, load_s, params
        if enc is None:
            t0 = time.time()
            enc = load_encoder(a.model, device, a)
            load_s, params = round(time.time() - t0, 2), enc.num_params()
            log(f"{model_id} loaded on {device} in {load_s:.1f}s, params={params:,}, dim={enc.dim}")
        return enc

    # --- gallery ------------------------------------------------------------------------------
    qsettings = settings_for(a.model, device, a)
    isettings = index_settings(qsettings)
    if a.max_gallery:
        enc = get_enc()  # smoke: just prove it encodes
        ims = [get_store().get(i) for i in corpus_ids[:a.max_gallery]]
        cuda.reset()
        t = time.time()
        g = enc.encode_images(ims, batch_size=batch)
        cuda.sync()
        qs = queries[:a.limit or 2]
        qe = encode_queries(enc, qs, get_store(), batch)
        Q = np.stack([qe[q.qid] for q in qs])
        log(f"smoke: gallery {g.shape} queries {Q.shape} in {time.time() - t:.1f}s, peak {cuda.peak_gib()} GiB; "
            f"norms {np.linalg.norm(g, axis=1).round(3).tolist()}; Q@G^T=\n{np.round(Q @ g.T, 3)}")
        return
    base_dir = CACHE / cache_tag(ADAPTER_BASE[a.model]) if a.model in ADAPTER_BASE else None
    if base_dir is not None and not cached_index_ok(idx_path, idx_stats, corpus_ids, isettings):
        # adapter model: the gallery IS the base model's; reuse (copy) its cache, encoding it there if needed
        b_idx, b_stats = base_dir / idx_path.name, base_dir / idx_stats.name
        if not cached_index_ok(b_idx, b_stats, corpus_ids, isettings):
            from cir.index import build_index
            get_enc()
            log(f"encoding the BASE gallery ({len(corpus_ids)} images, adapter disabled) -> {b_idx}")
            s = build_index(get_store(), enc, b_idx, batch_size=batch)
            write_json(b_stats, {"model_id": MODELS[ADAPTER_BASE[a.model]][0], "settings": isettings,
                                 "params": params, "n": s["n"], "seconds": round(s["seconds"], 2),
                                 "ms_per_image": round(1000 * s["seconds"] / max(s["n"], 1), 2),
                                 "peak_mem_gb": round(s["peak_mem_gb"], 3), "gpu": gpu_name()})
        import shutil
        cdir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(b_idx, idx_path)
        shutil.copyfile(b_stats, idx_stats)
        log(f"gallery = base model's cache, copied from {b_idx}")
    if cached_index_ok(idx_path, idx_stats, corpus_ids, isettings):
        log(f"gallery cached: {idx_path}")
        gstats = read_json(idx_stats)
    else:
        from cir.index import build_index
        get_enc()
        log(f"encoding gallery ({len(corpus_ids)} images, batch {batch})")
        cuda.reset()
        s = build_index(get_store(), enc, idx_path, batch_size=batch)  # store ids == corpus ids
        gstats = {"model_id": model_id, "settings": isettings, "params": params, "n": s["n"],
                  "seconds": round(s["seconds"], 2),
                  "ms_per_image": round(1000 * s["seconds"] / max(s["n"], 1), 2),
                  "peak_mem_gb": round(s["peak_mem_gb"], 3), "gpu": gpu_name()}
        write_json(idx_stats, gstats)
        log(f"gallery: {s['n']} images in {s['seconds']:.1f}s, peak {s['peak_mem_gb']:.2f} GiB")
    G = load_gallery(idx_path, corpus_ids)

    # --- composed queries ---------------------------------------------------------------------
    rows, texts = load_emb(cq_path)
    meta = read_json(cq_path.with_suffix(".meta.json"), {}) or {}
    if rows and meta.get("settings") != qsettings:
        log("query cache settings differ: re-encoding every query")
        rows, texts = {}, {}
    refs = dict(zip(meta.get("qids", []), meta.get("refs", []))) if rows else {}
    todo = [q for q in queries if q.qid not in rows or texts.get(q.qid) != q.text
            or refs.get(q.qid) != "|".join(q.ref_ids)]
    q_ms = None
    if todo:
        log(f"encoding {len(todo)} composed queries (batch {batch})")
        cuda.reset()
        t = time.time()
        new = encode_queries(get_enc(), todo, get_store(), batch)
        cuda.sync()
        dt = time.time() - t
        q_ms = round(1000 * dt / len(todo), 2)
        q_peak = cuda.peak_gib()
        for q in todo:
            rows[q.qid], texts[q.qid], refs[q.qid] = new[q.qid], q.text, "|".join(q.ref_ids)
        save_cq(cq_path, rows, texts, qsettings, refs)
        eff["query_encode"] = {"n": len(todo), "seconds": round(dt, 2), "ms_per_query": q_ms,
                               "peak_mem_gib": q_peak, "batch": batch,
                               "note": "includes decoding the reference image(s) from parquet"}
    else:
        log(f"queries cached: {cq_path}")
    Q = np.stack([rows[q.qid] for q in queries]).astype(np.float32)

    # --- score + metrics ----------------------------------------------------------------------
    t = time.time()
    ranked = rank_with_subsets(Q, G, queries, corpus_ids, subsets, k=50)
    search_ms = 1000 * (time.time() - t) / max(len(queries), 1)
    gt_q = {q.qid: gt[q.qid] for q in queries if gt and q.qid in gt}
    m = None
    if gt_q:
        m = evaluate(ranked, gt_q, {q: subsets[q] for q in gt_q if q in subsets} if subsets else None)
        m = {k: round(v, 3) for k, v in m.items()}
        write_json(run_dir / "metrics.json", {"model": a.model, "model_id": model_id, "split": a.split,
                                              "n_queries": len(gt_q), "zero_shot": m,
                                              "cache": {"index": str(idx_path), "cq_emb": str(cq_path)}})
    else:  # private split (PinPoint): no gt, so only the caches and efficiency.json are produced
        log(f"no ground truth for split {a.split}: caches written, metrics skipped")
    params = params or gstats.get("params") or eff.get("params")
    if load_s is not None:
        eff["model_load_seconds"] = load_s
    eff.update({"model": a.model, "model_id": model_id, "params": params, "device": device, "gpu": gpu_name(),
                "mem_unit": "GiB", "settings": qsettings,
                "gallery_encode": {k: gstats.get(k) for k in ("n", "seconds", "ms_per_image", "peak_mem_gb", "gpu")},
                "search_ms_per_query": round(search_ms, 3)})
    eff.setdefault("query_encode", {"note": "cached; no measurement in this process"})
    peaks = [x for x in (gstats.get("peak_mem_gb"), eff["query_encode"].get("peak_mem_gib")) if x is not None]
    eff["peak_gpu_mem_gib"] = max(peaks) if peaks else None
    write_json(run_dir / "efficiency.json", eff)
    msq = eff["query_encode"].get("ms_per_query")
    if m is None:
        print(f"ZS {a.model} split={a.split}: {len(queries)} queries embedded, no gt "
              f"(ms/query={msq}, gallery {gstats.get('seconds')}s, peak {eff['peak_gpu_mem_gib']} GiB) -> {run_dir}",
              flush=True)
        return None
    print(f"ZS {a.model} R@1={m['R@1']:.2f} R@5={m['R@5']:.2f} R@10={m['R@10']:.2f} R@50={m['R@50']:.2f} "
          f"mAP@10={m['mAP@10']:.2f} Rsub@1={m.get('Rsub@1', float('nan')):.2f} params={(params or 0) / 1e9:.3f}B "
          f"(n={len(gt_q)}, ms/query={msq}, gallery {gstats.get('seconds')}s, "
          f"peak {eff['peak_gpu_mem_gib']} GiB) -> {run_dir}", flush=True)
    return m


if __name__ == "__main__":
    main()
