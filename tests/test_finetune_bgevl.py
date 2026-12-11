"""scripts/finetune_bgevl.py pieces with a tiny random CLIP (no download), plus the bge-vl-*-ft registration."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_retriever as er  # noqa: E402
import finetune_bgevl as ft  # noqa: E402
import fuse_extra as fx  # noqa: E402
import run_pipeline as rp  # noqa: E402
import train_combiner as tc  # noqa: E402

from cir.data import Query  # noqa: E402


def tiny_clip(layers=3):
    from transformers import CLIPConfig, CLIPModel
    cfg = CLIPConfig(
        text_config=dict(vocab_size=99, hidden_size=32, intermediate_size=37, num_hidden_layers=2,
                         num_attention_heads=4, max_position_embeddings=20),
        vision_config=dict(hidden_size=32, intermediate_size=37, num_hidden_layers=layers, num_attention_heads=4,
                           image_size=16, patch_size=8),
        projection_dim=24)
    torch.manual_seed(0)
    return CLIPModel(cfg).eval()


def test_compose_matches_eval_retriever_query():
    t, i = torch.randn(4, 24), torch.randn(4, 24)
    want = er._l2(t + i)  # BGEVLEncoder.encode_queries: _l2(text_feat + image_feat)
    np.testing.assert_allclose(ft.compose(t, i).numpy(), want, atol=1e-6)


def test_query_embeddings_single_and_multi_reference():
    T, raw = torch.randn(3, 8), torch.randn(5, 8)
    pos = {f"i{j}": j for j in range(5)}
    qs = [Query("a", "x", ["i1"]), Query("b", "y", ["i2", "i4"]), Query("c", "z", [])]
    Q = ft.query_embeddings(T, raw, qs, pos)
    np.testing.assert_allclose(Q[0], ft.compose(T[0:1], raw[1:2])[0].numpy(), atol=1e-6)
    two = ft.compose(T[1:2], raw[2:3]) + ft.compose(T[1:2], raw[4:5])   # eval_retriever: mean then normalise
    np.testing.assert_allclose(Q[1], F.normalize(two, dim=-1)[0].numpy(), atol=1e-6)
    np.testing.assert_allclose(Q[2], F.normalize(T[2], dim=-1).numpy(), atol=1e-6)  # text-only query


def test_contrastive_loss_masks_duplicate_targets_and_reference():
    q = F.normalize(torch.randn(3, 6), dim=-1)
    t = q.clone()
    tgt = torch.tensor([10, 11, 10])  # rows 0 and 2 share a target image
    ref = torch.tensor([11, 12, 13])  # row 0's reference is row 1's target
    got = ft.contrastive_loss(q, t, 10.0, tgt, ref)
    L = 10.0 * q @ t.T
    m = torch.zeros(3, 3, dtype=torch.bool)
    m[0, 2] = m[2, 0] = True  # duplicate target
    m[0, 1] = True            # reference of row 0
    L = L.masked_fill(m, float("-inf"))
    y = torch.arange(3)
    want = 0.5 * (F.cross_entropy(L, y) + F.cross_entropy(L.T, y))
    assert torch.allclose(got, want)
    # no masks needed when all ids differ: plain symmetric InfoNCE
    a = ft.contrastive_loss(q, t, 10.0, torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6]))
    LL = 10.0 * q @ t.T
    assert torch.allclose(a, 0.5 * (F.cross_entropy(LL, y) + F.cross_entropy(LL.T, y)))


@pytest.mark.parametrize("blocks,vision_layers_trained", [(-1, 0), (0, 0), (2, 2), (99, 3)])
def test_set_trainable(blocks, vision_layers_trained):
    m = tiny_clip(layers=3)
    c = ft.set_trainable(m, blocks)
    assert all(p.requires_grad for p in m.text_model.parameters()) and m.text_projection.weight.requires_grad
    assert m.logit_scale.requires_grad
    trained = [i for i, layer in enumerate(m.vision_model.encoder.layers)
               if any(p.requires_grad for p in layer.parameters())]
    assert trained == list(range(3 - vision_layers_trained, 3))
    assert m.visual_projection.weight.requires_grad == (blocks >= 0)
    assert m.vision_model.embeddings.patch_embedding.weight.requires_grad == (blocks >= 3)
    assert c["trainable"] == sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert (c["trainable_vision"] == 0) == (blocks < 0)


def test_train_step_on_tiny_clip_updates_only_trainable_params():
    m = tiny_clip().train()
    ft.set_trainable(m, 1)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    ids = torch.randint(1, 99, (4, 7))
    px = torch.randn(8, 3, 16, 16)
    img = ft._feat(m.get_image_features(pixel_values=px))
    txt = ft._feat(m.get_text_features(input_ids=ids, attention_mask=torch.ones_like(ids)))
    q = ft.compose(txt, img[:4])
    loss = ft.contrastive_loss(q, F.normalize(img[4:], dim=-1), m.logit_scale.exp(),
                               torch.arange(4), torch.arange(4) + 10)
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.1)
    loss.backward()
    opt.step()
    for n, p in m.named_parameters():
        changed = not torch.equal(before[n], p.detach())
        if not p.requires_grad:
            assert not changed, n
    assert not torch.equal(before["text_projection.weight"], m.text_projection.weight)
    assert torch.equal(before["vision_model.encoder.layers.0.mlp.fc1.weight"],
                       m.vision_model.encoder.layers[0].mlp.fc1.weight)


def test_dev_split_is_train_combiner_split_and_disjoint_by_reference():
    qs = [Query(f"q{i}", "t", [f"r{i % 17}"]) for i in range(200)]
    tr, dev = tc.split_by_reference(qs, 0.05, 0)
    assert len(dev) >= 10 and not ({qs[i].ref_ids[0] for i in tr} & {qs[i].ref_ids[0] for i in dev})
    assert sorted(tr + dev) == list(range(200))


def test_usable_drops_missing_images_and_gt():
    bank = ft.Bank(["a", "b", "c"], [None] * 3)
    qs = [Query("1", "t", ["a"]), Query("2", "t", ["x"]), Query("3", "t", ["b"]), Query("4", "t", ["a"])]
    keep, drop = ft.usable(qs, {"1": ["b"], "2": ["a"], "3": ["zz"]}, bank)
    assert [q.qid for q in keep] == ["1"] and drop == {"no_gt": 1, "missing_image": 2}
    ts = ft.TrainSet("cirr", keep, {"1": ["b"]}, bank)
    assert ts.ref.tolist() == [0] and ts.tgt.tolist() == [1]


def test_mixed_batches_single_set_is_a_permutation_per_epoch():
    s = ft.MixedBatches([10], 4, np.array([1.0]), steps=3, seed=0)
    for _ in range(2):
        rows = [i for b in s for (_, i) in b]
        assert sorted(rows) == list(range(10))


def test_mixed_batches_one_set_per_batch_and_probabilities():
    s = ft.MixedBatches([50, 50], 5, np.array([0.8, 0.2]), steps=2000, seed=1)
    picks = []
    for b in s:
        assert len({k for k, _ in b}) == 1
        picks.append(b[0][0])
    assert abs(np.mean(np.array(picks) == 0) - 0.8) < 0.03


def test_set_probs():
    np.testing.assert_allclose(ft.set_probs(["cirr", "fiq"], [300, 100], None), [0.75, 0.25])
    np.testing.assert_allclose(ft.set_probs(["cirr", "fiq"], [300, 100], ["fiq=1", "cirr=3"]), [0.75, 0.25])
    np.testing.assert_allclose(ft.set_probs(["cirr", "fiq"], [300, 100], ["1", "1"]), [0.5, 0.5])
    with pytest.raises(SystemExit):
        ft.set_probs(["cirr"], [3], ["nope=1"])


def test_ft_models_registered_for_eval_retriever_and_fuse_extra(tmp_path, monkeypatch):
    for name, base in (("bge-vl-base-ft", "bge-vl-base"), ("bge-vl-large-ft", "bge-vl-large")):
        assert er.MODELS[name][1] == "bge" and name in er.LOCAL_MODELS
        assert er.cache_tag(name) == rp.tag(fx.EXTRA_IDS[name]) == name  # same cache folder for both scripts
        assert ft.BASES[base][1] == name
    assert er.cache_tag("bge-vl-base") == rp.tag(fx.EXTRA_IDS["bge-vl-base"])  # hub models unchanged
    d = tmp_path / "m"
    d.mkdir()
    (d / "model.safetensors").write_bytes(b"x" * 100)
    monkeypatch.setitem(er.MODELS, "bge-vl-base-ft", (str(d), "bge", 64))
    a = SimpleNamespace(dtype=None)
    s1 = er.settings_for("bge-vl-base-ft", "cuda", a)
    assert s1["model_id"] == "bge-vl-base-ft" and s1["dtype"] == "torch.float16"
    (d / "model.safetensors").write_bytes(b"y" * 100)
    assert er.settings_for("bge-vl-base-ft", "cuda", a)["weights"] != s1["weights"]  # retrain -> stale caches
    assert "weights" not in er.settings_for("bge-vl-base", "cuda", a)
