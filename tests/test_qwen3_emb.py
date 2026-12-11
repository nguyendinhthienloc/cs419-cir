"""qwen3-vl-emb-2b in scripts/eval_retriever.py: prompt format, pooling, settings/caches, registration, and the
encoder on a tiny random Qwen3-VL with a stub tokenizer (no download)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_retriever as er  # noqa: E402
import fuse_extra as fx  # noqa: E402
import run_pipeline as rp  # noqa: E402

from cir.data import Query  # noqa: E402

IMG_PAD, VSTART, VEND = 150, 152, 153


# ----------------------------------------------------------------------------- pure helpers

def test_prompt_matches_chat_template():
    inst = er.QWEN3_CIRR_INSTRUCTION
    assert er.qwen3_prompt("make it red", 1, inst) == (
        "<|im_start|>system\nGiven an image, find a similar everyday image with the described changes:<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>make it red<|im_end|>\n"
        "<|im_start|>assistant\n")
    # images first, interleaved; instruction gets a "." unless it ends in punctuation; empty user -> NULL
    two = er.qwen3_prompt("x", 2, "Find it")
    assert "system\nFind it.<|im_end|>" in two
    assert "user\n" + "<|vision_start|><|image_pad|><|vision_end|>" * 2 + "x<|im_end|>" in two
    assert "user\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>" in er.qwen3_prompt(None, 1, "a")
    assert "user\nNULL<|im_end|>" in er.qwen3_prompt(None, 0, "a")
    assert er._punct("  Represent the user's input.  ") == "Represent the user's input."


def test_last_token_pool_right_and_left_padding():
    h = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    right = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
    left = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])
    torch.testing.assert_close(er.last_token_pool(h, right), torch.stack([h[0, 1], h[1, 3]]))
    torch.testing.assert_close(er.last_token_pool(h, left), torch.stack([h[0, 3], h[1, 3]]))


def test_registration_and_cache_folder():
    assert er.MODELS["qwen3-vl-emb-2b"] == ("Qwen/Qwen3-VL-Embedding-2B", "qwen3", 4)
    assert fx.EXTRA_IDS["qwen3-vl-emb-2b"] == "Qwen/Qwen3-VL-Embedding-2B"
    assert er.cache_tag("qwen3-vl-emb-2b") == rp.tag(fx.EXTRA_IDS["qwen3-vl-emb-2b"]) == "Qwen__Qwen3-VL-Embedding-2B"


def test_settings_and_index_settings():
    a = SimpleNamespace(dtype=None, instruction=None, min_image_tokens=None, max_image_tokens=None, multi_ref=None)
    s = er.settings_for("qwen3-vl-emb-2b", "cuda", a)
    assert s["dtype"] == "torch.bfloat16" and (s["min_image_tokens"], s["max_image_tokens"]) == (4, 320)
    assert s["instruction"] == er.QWEN3_CIRR_INSTRUCTION and s["multi_ref"] == "interleave"
    gi = er.index_settings(s)
    assert "instruction" not in gi and "multi_ref" not in gi
    assert gi["gallery_instruction"] == er.QWEN3_DEFAULT_INSTRUCTION
    # query-only knobs leave the gallery cache valid; the pixel budget does not
    s2 = er.settings_for("qwen3-vl-emb-2b", "cuda", SimpleNamespace(**{**vars(a), "instruction": "x",
                                                                       "multi_ref": "mean"}))
    assert er.index_settings(s2) == gi and s2 != s
    s3 = er.settings_for("qwen3-vl-emb-2b", "cuda", SimpleNamespace(**{**vars(a), "max_image_tokens": 200}))
    assert er.index_settings(s3) != gi
    # GME unchanged: card budget defaults and its own gallery instruction
    g = er.settings_for("gme-2b", "cuda", a)
    assert (g["min_image_tokens"], g["max_image_tokens"]) == (256, 1280)
    assert er.index_settings(g)["gallery_instruction"] == er.GME_DEFAULT_INSTRUCTION


class _RecEnc:
    """Records what encode_queries hands to the encoder; embedding = one-hot of the number of images."""
    dim = 4

    def __init__(self, multi):
        self.multi_image, self.calls = multi, []

    def encode_queries(self, images, texts):
        self.calls.append((images, texts))
        out = np.zeros((len(images), 4), np.float32)
        for i, im in enumerate(images):
            n = 0 if im is None else (len(im) if isinstance(im, list) else 1)
            out[i, n] = 1
        return out


class _Store:
    def get(self, i):
        return f"img:{i}"


def test_encode_queries_interleaves_or_averages_refs():
    qs = [Query("a", "t1", ["r1"]), Query("b", "t2", ["r1", "r2"]), Query("c", "t3", [])]
    multi = _RecEnc(True)
    e = er.encode_queries(multi, qs, _Store(), batch=8)
    assert multi.calls == [([["img:r1"], ["img:r1", "img:r2"], None], ["t1", "t2", "t3"])]
    np.testing.assert_allclose(e["b"], [0, 0, 1, 0])  # one embedding of the 2-image prompt
    mean = _RecEnc(False)
    e = er.encode_queries(mean, qs, _Store(), batch=8)
    assert mean.calls[0][0] == ["img:r1", "img:r1", "img:r2", None]
    np.testing.assert_allclose(e["b"], [0, 1, 0, 0])  # mean of the two single-image embeddings


# ----------------------------------------------------------------------------- encoder on a tiny model

def tiny_qwen3vl():
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    cfg = Qwen3VLConfig(
        text_config=dict(vocab_size=200, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=1024,
                         rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1],
                                       "mrope_interleaved": True}),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=48, num_heads=4, out_hidden_size=32,
                           patch_size=16, spatial_merge_size=2, temporal_patch_size=2,
                           deepstack_visual_indexes=[0], num_position_embeddings=64),
        image_token_id=IMG_PAD, video_token_id=151, vision_start_token_id=VSTART, vision_end_token_id=VEND)
    torch.manual_seed(0)
    return Qwen3VLForConditionalGeneration(cfg).eval()


class FakeProcessor:
    """Stands in for Qwen3VLProcessor: a real Qwen2VLImageProcessor (patch 16, merge 2) + a char-level stub
    tokenizer; expands each <|image_pad|> to the image's merged-token count, right-pads with 0."""

    def __init__(self, ignore_size=False):
        from transformers import Qwen2VLImageProcessor
        self.ip = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2,
                                        image_mean=[0.5] * 3, image_std=[0.5] * 3)
        self.ignore_size, self.sizes = ignore_size, []
        self.tokenizer = SimpleNamespace(padding_side="right",
                                         convert_tokens_to_ids=lambda t: {"<|image_pad|>": IMG_PAD}[t])

    def __call__(self, text, images=None, size=None, padding=True, truncation=True, max_length=None,
                 return_tensors="pt"):
        self.sizes.append(size)
        out = {}
        if images:
            kw = {"size": {"shortest_edge": 64 * 1024, "longest_edge": 128 * 1024} if self.ignore_size else size}
            out = dict(self.ip(images=images, return_tensors="pt", **kw))
        grids, rows = list(out.get("image_grid_thw", [])), []
        for p in text:
            p = p.replace("<|vision_start|>", "\x01").replace("<|vision_end|>", "\x02")
            pieces, row = p.split("<|image_pad|>"), []
            for k, piece in enumerate(pieces):
                row += [VSTART if c == "\x01" else VEND if c == "\x02" else 3 + ord(c) % 140 for c in piece]
                if k < len(pieces) - 1:
                    row += [IMG_PAD] * (int(grids.pop(0).prod()) // 4)
            rows.append(row)
        n = max(map(len, rows))
        ids = torch.tensor([r + [0] * (n - len(r)) for r in rows])
        am = torch.tensor([[1] * len(r) + [0] * (n - len(r)) for r in rows])
        out.update(input_ids=ids, attention_mask=am, mm_token_type_ids=(ids == IMG_PAD).int())
        return out


def make_encoder(monkeypatch, **kw):
    import transformers
    proc = kw.pop("proc", None) or FakeProcessor()
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **k: proc)
    enc = er.Qwen3VLEmbEncoder("tiny", "cpu", load_model=False, **kw)
    enc.model = tiny_qwen3vl()
    return enc, proc


def _im(w, h, c):
    return Image.new("RGB", (w, h), c)


def test_encoder_budget_padding_invariance_and_multi_image(monkeypatch):
    enc, proc = make_encoder(monkeypatch, max_image_tokens=8)
    assert enc.check_tokens <= 8 and enc.dim == 32
    a, b = _im(64, 48, (200, 10, 10)), _im(300, 200, (10, 10, 200))
    g = enc.encode_images([a, b], batch_size=2)
    np.testing.assert_allclose(np.linalg.norm(g, axis=1), 1, rtol=1e-5)
    # batched (right-padded) == one at a time
    np.testing.assert_allclose(g, np.concatenate([enc.encode_images([a]), enc.encode_images([b])]), atol=1e-5)
    # every processor call carried the pixel budget
    assert proc.sizes and all(s == {"shortest_edge": 4 * 1024, "longest_edge": 8 * 1024} for s in proc.sizes)
    q = enc.encode_queries([a, [a, b], None], ["red", "red", "red"])
    assert q.shape == (3, 32)
    assert not np.allclose(q[0], q[1]) and not np.allclose(q[0], q[2])  # the 2nd image and no image matter
    np.testing.assert_allclose(q[0], enc.encode_queries([[a]], ["red"])[0], atol=1e-5)  # image == [image]
    # the query instruction differs from the gallery one
    assert not np.allclose(enc.encode_queries([a], [""])[0], g[0], atol=1e-4)


def test_encoder_refuses_ignored_pixel_budget(monkeypatch):
    with pytest.raises(RuntimeError, match="pixel budget"):
        make_encoder(monkeypatch, proc=FakeProcessor(ignore_size=True), max_image_tokens=8)
