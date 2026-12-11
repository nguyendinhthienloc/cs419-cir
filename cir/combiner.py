"""CLIP4Cir-style Combiner on frozen SigLIP2 features (reference image emb + instruction emb -> query emb).

    r' = Dropout(ReLU(W_r r)),  t' = Dropout(ReLU(W_t t))          (D -> H)
    h  = [r'; t']                                                   (2H)
    m  = W_o Dropout(ReLU(W_c h))                                   (2H -> 2H -> D)
    λ  = sigmoid(W_g2 Dropout(ReLU(W_g1 h)))                        (2H -> H -> 1)
    q  = normalize(λ·t + (1 − λ)·r + m)

Inputs are unit-norm SigLIP2 embeddings [B, D]; the output is unit-norm [B, D], comparable to the image index by
dot product. Trained by scripts/train_combiner.py on CIRR train only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(d_in: int, d_out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_out), nn.ReLU(), nn.Dropout(dropout))


class Combiner(nn.Module):
    def __init__(self, dim: int = 1152, hidden: int = 2048, dropout: float = 0.5):
        super().__init__()
        self.dim, self.hidden, self.dropout = int(dim), int(hidden), float(dropout)
        self.proj_r = _block(dim, hidden, dropout)
        self.proj_t = _block(dim, hidden, dropout)
        self.mlp = nn.Sequential(_block(2 * hidden, 2 * hidden, dropout), nn.Linear(2 * hidden, dim))
        self.gate = nn.Sequential(_block(2 * hidden, hidden, dropout), nn.Linear(hidden, 1))

    def config(self) -> dict:
        return {"dim": self.dim, "hidden": self.hidden, "dropout": self.dropout}

    def forward(self, r: torch.Tensor, t: torch.Tensor, return_gate: bool = False):
        h = torch.cat([self.proj_r(r), self.proj_t(t)], dim=-1)
        lam = torch.sigmoid(self.gate(h))  # [B, 1]
        q = (lam * t + (1 - lam) * r + self.mlp(h)).float()
        q = F.normalize(q, dim=-1)
        return (q, lam.squeeze(-1)) if return_gate else q

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, path: str | Path, meta: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        state = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        torch.save({"config": self.config(), "state_dict": state, "meta": meta or {}}, tmp)
        tmp.replace(path)  # atomic, safe on Google Drive
        return path

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "Combiner":
        ck = torch.load(Path(path), map_location="cpu", weights_only=True)
        m = cls(**ck["config"])
        m.load_state_dict(ck["state_dict"])
        m.meta = ck.get("meta", {})
        return m.to(device).eval()

    @torch.no_grad()
    def encode_queries(self, r, t, batch: int = 4096) -> np.ndarray:
        """Unit-norm float32 [B, D] query embeddings from reference (r) and instruction (t) embeddings.

        r and t are numpy arrays or tensors [B, D]; rows are re-normalised first (the mean of two reference
        embeddings has norm < 1). Runs in eval mode (no dropout) on the module's device."""
        was_training = self.training
        self.eval()
        dev = next(self.parameters()).device
        r = F.normalize(torch.as_tensor(np.asarray(r, np.float32) if not torch.is_tensor(r) else r).float(), dim=-1)
        t = F.normalize(torch.as_tensor(np.asarray(t, np.float32) if not torch.is_tensor(t) else t).float(), dim=-1)
        if r.shape != t.shape:
            raise ValueError(f"r {tuple(r.shape)} and t {tuple(t.shape)} differ")
        out = [self(r[i:i + batch].to(dev), t[i:i + batch].to(dev)).float().cpu()
               for i in range(0, len(r), batch)]
        self.train(was_training)
        return (torch.cat(out).numpy().astype(np.float32) if out
                else np.zeros((0, self.dim), np.float32))
