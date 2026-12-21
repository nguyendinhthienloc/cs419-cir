"""Vocabulary pruning for Qwen3-VL backbones (Qwen3-VL-Embedding-2B, Qwen3-VL-Reranker-2B).

Each model stores a 151,936 x 2,048 token-embedding matrix (311M parameters), but English retrieval prompts use a
small part of it. Pruning keeps only the rows in `keep` (the most frequent BPE ids, every special/added token, and
every id that our prompts tokenize to), so the parameter count drops while the outputs stay identical: an
embedding lookup of a kept row returns the same vector. Input ids are remapped old -> new before the forward pass,
and the config's special-token ids (image/video pads, vision start/end) are remapped too, because the Qwen3-VL
model finds image placeholders by comparing input_ids with config.image_token_id.

Disclosed in the report: no retraining, no distillation; scripts/prune_vocab_check.py verifies identical outputs.
"""
from __future__ import annotations

from typing import Iterable

SPECIAL_ID_FIELDS = ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")


def keep_ids(tokenizer, texts: Iterable[str], n_base: int = 32000) -> list[int]:
    """Sorted ids to keep: 0..n_base-1, all special/added tokens, and every id any of `texts` tokenizes to."""
    keep = set(range(min(n_base, len(tokenizer))))
    keep.update(int(i) for i in tokenizer.all_special_ids)
    keep.update(int(i) for i in tokenizer.get_added_vocab().values())
    for t in texts:
        keep.update(tokenizer(t, add_special_tokens=False)["input_ids"])
    return sorted(keep)


class VocabPruner:
    """Prunes `embed_module`'s rows to `keep` in place and remaps ids. `configs`: every config object whose
    special-token ids the model reads at forward time (for Qwen3-VL: the backbone's config)."""

    def __init__(self, embed_owner, attr: str, keep: list[int], configs: Iterable = ()):
        import torch
        emb = getattr(embed_owner, attr)
        W = emb.weight.data
        self.old_vocab = int(W.shape[0])
        keep_t = torch.as_tensor(sorted(set(int(i) for i in keep)), dtype=torch.long)
        if int(keep_t.max()) >= self.old_vocab or int(keep_t.min()) < 0:
            raise ValueError("keep ids out of range")
        self.lut = torch.full((self.old_vocab,), -1, dtype=torch.long)
        self.lut[keep_t] = torch.arange(len(keep_t))
        new = torch.nn.Embedding(len(keep_t), W.shape[1], device=W.device, dtype=W.dtype)
        new.weight.data.copy_(W[keep_t.to(W.device)])
        new.weight.requires_grad_(False)
        setattr(embed_owner, attr, new)
        self.removed_params = (self.old_vocab - len(keep_t)) * int(W.shape[1])
        self.n_keep = len(keep_t)
        seen = set()
        for c in configs:
            if c is None or id(c) in seen:
                continue
            seen.add(id(c))
            for f in SPECIAL_ID_FIELDS:
                v = getattr(c, f, None)
                if isinstance(v, int):
                    nv = int(self.lut[v])
                    if nv < 0:
                        raise ValueError(f"special token {f}={v} was pruned")
                    setattr(c, f, nv)
        self._lut_dev = {}

    def remap(self, input_ids):
        """old ids -> new ids (same device); raises if an id was pruned."""
        dev = input_ids.device
        lut = self._lut_dev.get(dev)
        if lut is None:
            lut = self._lut_dev[dev] = self.lut.to(dev)
        out = lut[input_ids]
        if bool((out < 0).any()):
            bad = sorted(set(input_ids[out < 0].tolist()))[:10]
            raise KeyError(f"pruned token ids in input: {bad}")
        return out


def qwen3vl_prune(backbone, keep: list[int]) -> VocabPruner:
    """Prune a Qwen3VLModel (the `.model` of Qwen3VLForConditionalGeneration) in place."""
    lm = backbone.language_model
    return VocabPruner(lm, "embed_tokens", keep, configs=[backbone.config, getattr(backbone.config, "text_config", None)])
