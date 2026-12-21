"""Paths and run settings. Set CIR_ROOT to a Google Drive folder on Colab
(e.g. /content/drive/MyDrive/cs419-cir) so data, caches and outputs persist there."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("CIR_ROOT") or REPO)

DATA = ROOT / "data"
CACHE = ROOT / "cache"
OUTPUTS = ROOT / "outputs"
CODABENCH = REPO / "data" / "codabench"  # small CSVs, committed in the repo
# Image folder override (e.g. /content/pinpoint_images on local Colab disk): beats DATA/images and HF parquet.
IMAGE_ROOT = Path(os.environ["CIR_IMAGE_ROOT"]) if os.environ.get("CIR_IMAGE_ROOT") else None


def load_config(path: str | Path = REPO / "configs" / "default.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
