"""scripts/finetune_qwen3emb.py (query-side LoRA on Qwen3-VL-Embedding) on a tiny random Qwen3-VL with a stub
processor (no download), plus the qwen3-vl-emb-2b-ft registration in eval_retriever / fuse_extra."""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

pytest.importorskip("peft")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_retriever as er  # noqa: E402
import finetune_qwen3emb as fq  # noqa: E402
import fuse_extra as fx  # noqa: E402

from cir.data import Query  # noqa: E402
from tests.test_qwen3_emb import make_encoder, tiny_qwen3vl  # noqa: E402


def _png(color, size=(48, 40)) -> bytes:
    import io
    b = io.BytesIO()
    Image.new("RGB", size, color).save(b, format="PNG")
    return b.getvalue()


# ----------------------------------------------------------------------------- LoRA targets + params

def test_target_regex_llm_only_unless_vision():
    names = [n for n, m in tiny_qwen3vl().named_modules() if isinstance(m, torch.nn.Linear)]
    llm = [n for n in names if re.fullmatch(fq.lora_target_regex(False), n)]
    assert len(llm) == 2 * 7 and all(".language_model.layers." in n for n in llm)
    both = [n for n in names if re.fullmatch(fq.lora_target_regex(True), n)]
    vis = sorted(set(both) - set(llm))
    assert len(vis) == 2 * 4 and all(".visual.blocks." in n for n in vis)  # mergers and lm_head untouched
    assert not any("merger" in n or "lm_head" in n for n in both)


def test_apply_lora_counts_and_freezing():
    m = tiny_qwen3vl()
    n_base = sum(p.numel() for p in m.parameters())
    pm, c = fq.apply_lora(m, r=4, alpha=8, dropout=0.0)
    # per layer r * (in + out): q 32->32, k/v 32->16, o 32->32, gate/up 32->48, down 48->32
    per_layer = 4 * ((32 + 32) + 2 * (32 + 16) + (32 + 32) + 2 * (32 + 48) + (48 + 32))
    assert c["lora"] == 2 * per_layer and c["lora_vision"] == 0 and c["lora_modules"] == 14
    assert c["base"] == n_base and c["total"] == n_base + c["lora"]
    assert all("lora_" in n for n, p in pm.named_parameters() if p.requires_grad)
    assert type(m).__name__ == "Qwen3VLForConditionalGeneration"  # injected in place
    _, cv = fq.apply_lora(tiny_qwen3vl(), r=4, alpha=8, dropout=0.0, vision=True)
    assert cv["lora_vision"] == 2 * 4 * ((32 + 96) + (32 + 32) + (32 + 48) + (48 + 32)) and cv["lora_modules"] == 22


# ----------------------------------------------------------------------------- loss

def test_bank_info_nce_masks_and_matches_cross_entropy():
    torch.manual_seed(0)
    q, bank = F.normalize(torch.randn(3, 8), dim=-1), F.normalize(torch.randn(10, 8), dim=-1)
    y = torch.tensor([2, 5, 7])
    mr, mc = torch.tensor([0, 0, 2]), torch.tensor([1, 3, 0])
    got = fq.bank_info_nce(q, bank, y, mr, mc, 30.0)
    logits = 30.0 * q @ bank.T
    logits[0, 1] = logits[0, 3] = logits[2, 0] = float("-inf")
    torch.testing.assert_close(got, F.cross_entropy(logits, y, reduction="none"))
    # no in-batch terms: per-query losses do not depend on the batch -> accumulation is exact
    torch.testing.assert_close(got[1:], fq.bank_info_nce(q[1:], bank, y[1:], torch.tensor([1]), torch.tensor([0]), 30.0))
    with pytest.raises(ValueError, match="positive is masked"):
        fq.bank_info_nce(q, bank, y, torch.tensor([1]), torch.tensor([5]), 30.0)


def test_qset_rows_refs_label_and_mask():
    bank = fq.Bank(["a", "b", "c", "d"], [None] * 4)
    qs = fq.QSet("x", [Query("q", "t", ["a", "c"])], {"q": ["b", "d", "zz"]}, bank)
    assert qs.rows(qs.queries[0]) == ([0, 2], 1, [0, 2, 3])


# ----------------------------------------------------------------------------- tiny end to end

def test_collates_match_encoder_and_lora_is_query_side_only(monkeypatch, tmp_path):
    enc, _ = make_encoder(monkeypatch, max_image_tokens=8)
    srcs = [_png((200, 10, 10)), _png((10, 200, 10), (64, 48)), _png((10, 10, 200))]
    ims = [fq.open_rgb(s) for s in srcs]
    base_g = enc.encode_images(ims, batch_size=3)
    # gallery collate + forward == eval_retriever.encode_images
    g = fq.encode_bank(enc, enc, srcs, batch=2, workers=0, desc="t")
    np.testing.assert_allclose(g, base_g, atol=1e-5)
    bank = fq.Bank(["i0", "i1", "i2"], srcs)
    queries = [Query("q0", "make it green", ["i0"]), Query("q1", "two refs", ["i0", "i2"])]
    base_q = enc.encode_queries([ims[0], [ims[0], ims[2]]], [q.text for q in queries])
    np.testing.assert_allclose(fq.encode_query_list(enc, enc, queries, bank, 2, 0), base_q, atol=1e-5)

    # LoRA (B = 0 at init) changes nothing until trained
    pm, c = fq.apply_lora(enc.model, r=4, alpha=8, dropout=0.0)
    enc.peft = pm
    np.testing.assert_allclose(fq.encode_query_list(enc, enc, queries, bank, 2, 0), base_q, atol=1e-5)
    qs = fq.QSet("t", queries, {"q0": ["i1"], "q1": ["i1"]}, bank)
    coll = fq.QueryCollate(enc, [qs])
    inputs, y, mr, mc, s = coll([(0, 0), (0, 1)])
    assert s == 0 and y.tolist() == [1, 1] and list(zip(mr.tolist(), mc.tolist())) == [(0, 0), (1, 0), (1, 2)]
    G = torch.as_tensor(g)
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=5e-2)
    enc.model.train()
    first = None
    for _ in range(5):
        loss = fq.bank_info_nce(enc.forward(inputs), G, y, mr, mc, 1 / 0.03).mean()
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first
    tuned_q = fq.encode_query_list(enc, enc, queries, bank, 2, 0)
    assert not np.allclose(tuned_q, base_q, atol=1e-4)
    np.testing.assert_allclose(enc.encode_images(ims, batch_size=3), base_g, atol=1e-5)  # gallery = base model

    # save -> reload through eval_retriever's adapter path gives the same queries and the base gallery
    pm.save_pretrained(tmp_path)
    assert (tmp_path / er.ADAPTER_FILE).exists()
    enc2, _ = make_encoder(monkeypatch, max_image_tokens=8)
    enc2.attach_adapter(str(tmp_path))
    np.testing.assert_allclose(enc2.encode_queries([ims[0], [ims[0], ims[2]]], [q.text for q in queries]),
                               tuned_q, atol=1e-5)
    np.testing.assert_allclose(enc2.encode_images(ims, batch_size=3), base_g, atol=1e-5)


# ----------------------------------------------------------------------------- registration

def test_ft_registration_and_shared_gallery_settings(monkeypatch, tmp_path):
    assert fq.BASE_ID == "Qwen/Qwen3-VL-Embedding-2B"
    assert er.MODELS["qwen3-vl-emb-2b-ft"][1] == "qwen3"
    assert Path(er.MODELS["qwen3-vl-emb-2b-ft"][0]) == er.FINETUNED / "qwen3-vl-emb-2b-lora"
    assert er.ADAPTER_BASE["qwen3-vl-emb-2b-ft"] == "qwen3-vl-emb-2b"
    assert er.cache_tag("qwen3-vl-emb-2b-ft") == "qwen3-vl-emb-2b-ft" == fx.EXTRA_IDS["qwen3-vl-emb-2b-ft"]
    (tmp_path / er.ADAPTER_FILE).write_bytes(b"x" * 100)
    monkeypatch.setitem(er.MODELS, "qwen3-vl-emb-2b-ft", (str(tmp_path), "qwen3", 4))
    a = SimpleNamespace(dtype=None, instruction=None, min_image_tokens=None, max_image_tokens=None, multi_ref=None)
    base, ft = er.settings_for("qwen3-vl-emb-2b", "cuda", a), er.settings_for("qwen3-vl-emb-2b-ft", "cuda", a)
    assert ft["model_id"] == base["model_id"] == "Qwen/Qwen3-VL-Embedding-2B"
    assert ft["adapter"] == "qwen3-vl-emb-2b-ft" and ft["adapter_weights"].startswith("100-")
    assert ft != base and er.index_settings(ft) == er.index_settings(base)  # same gallery cache, new queries
    (tmp_path / er.ADAPTER_FILE).write_bytes(b"y" * 100)
    assert er.settings_for("qwen3-vl-emb-2b-ft", "cuda", a)["adapter_weights"] != ft["adapter_weights"]


def test_sampler_fast_forward_is_exact():
    probs = np.array([0.7, 0.3])
    s_full = fq.MixedBatches([10, 8], 3, probs, 10, seed=42)
    full = list(s_full)
    s_res = fq.MixedBatches([10, 8], 3, probs, 10, seed=42)
    s_res.steps = 4
    for _ in s_res:
        pass
    s_res.steps = 6
    assert list(s_res) == full[4:]


def test_parser_resume_and_save_every():
    a = fq.build_parser().parse_args(["--resume", "--save-every", "50"])
    assert a.resume is True and a.save_every == 50
    b = fq.build_parser().parse_args([])
    assert b.resume is False and b.save_every == 100
