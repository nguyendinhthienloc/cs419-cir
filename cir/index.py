"""Retriever encoder (SigLIP / SigLIP2) and the pre-built image index."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from cir.data import ImageStore

TEXT_MAX_LEN = 64  # SigLIP was trained with padding="max_length", max_length=64


def _l2norm(x: torch.Tensor) -> np.ndarray:
    x = x.float()
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return x.cpu().numpy().astype(np.float32)


def _features(out) -> torch.Tensor:
    """get_*_features returns a tensor in older transformers and an output object in newer ones."""
    if isinstance(out, torch.Tensor):
        return out
    pooled = getattr(out, "pooler_output", None)
    if pooled is not None:
        return pooled
    return out[0] if isinstance(out, (tuple, list)) else out.last_hidden_state[:, 0]


class SigLIPEncoder:
    """Image and text towers of google/siglip2-so400m-patch14-384 (or SigLIP v1)."""

    def __init__(self, model_id: str, device: str = "cuda", dtype: torch.dtype | None = None):
        """dtype=None picks bfloat16 on CUDA if supported, else float16; CPU always uses float32."""
        from transformers import AutoModel, AutoProcessor

        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        if device == "cpu":
            dtype = torch.float32  # half-precision matmuls are slow / unsupported on CPU
        elif dtype is None:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model_id = model_id
        self.device = torch.device(device)
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(model_id)
        try:  # transformers >= 4.56 takes `dtype`; older versions only `torch_dtype`
            model = AutoModel.from_pretrained(model_id, dtype=dtype)
        except TypeError:
            model = AutoModel.from_pretrained(model_id, torch_dtype=dtype)
        self.model = model.to(self.device).eval()

    def num_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image], batch_size: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(images), batch_size):
            batch = [im.convert("RGB") for im in images[i:i + batch_size]]
            px = self.processor(images=batch, return_tensors="pt")["pixel_values"]
            px = px.to(self.device, dtype=self.dtype)
            out.append(_l2norm(_features(self.model.get_image_features(pixel_values=px))))
        return np.concatenate(out) if out else np.zeros((0, self.dim), np.float32)

    @torch.inference_mode()
    def encode_texts(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            # SigLIP2 model card: trained on lowercased text (harmless for SigLIP v1, whose tokenizer lowercases too)
            batch = [t.lower() for t in texts[i:i + batch_size]]
            enc = self.processor(text=batch, padding="max_length", max_length=TEXT_MAX_LEN,
                                 truncation=True, return_tensors="pt")
            ids = enc["input_ids"].to(self.device)
            kw = {"input_ids": ids}
            # SigLIP was trained without an attention mask; only pass one if the processor returns it
            if "attention_mask" in enc:
                kw["attention_mask"] = enc["attention_mask"].to(self.device)
            out.append(_l2norm(_features(self.model.get_text_features(**kw))))
        return np.concatenate(out) if out else np.zeros((0, self.dim), np.float32)

    @property
    def dim(self) -> int:
        cfg = self.model.config
        return getattr(getattr(cfg, "vision_config", cfg), "hidden_size")


def build_index(store: ImageStore, enc: SigLIPEncoder, out_path: Path, batch_size=64) -> dict:
    """Encode every image in `store`; save npz {ids: str[N], emb: float16[N, D]}; return {n, seconds, peak_mem_gb}."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cuda = enc.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(enc.device)
    t0 = time.perf_counter()
    ids = list(store.ids)
    chunks = []
    for i in tqdm(range(0, len(ids), batch_size), desc="index", unit="batch"):
        images = [store.get(x) for x in ids[i:i + batch_size]]  # lazy: decode one batch at a time
        chunks.append(enc.encode_images(images, batch_size=batch_size).astype(np.float16))
    emb = np.concatenate(chunks) if chunks else np.zeros((0, enc.dim), np.float16)
    if cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(enc.device) / 1024**3 if cuda else 0.0
    with open(out_path, "wb") as f:  # file handle: np.savez would otherwise append ".npz" to the name
        np.savez(f, ids=np.array(ids, dtype=str), emb=emb)
    return {"n": len(ids), "seconds": seconds, "peak_mem_gb": peak}


def load_index(path: Path) -> tuple[list[str], np.ndarray]:
    """Return (ids, emb) with emb as float32 [N, D]."""
    with np.load(Path(path), allow_pickle=False) as z:
        return [str(x) for x in z["ids"]], z["emb"].astype(np.float32)
