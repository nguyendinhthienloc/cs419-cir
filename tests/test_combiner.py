"""Combiner head, its trainer, and its stage-1 fusion in run_pipeline (no model downloads)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import run_pipeline as rp  # noqa: E402
import train_combiner as tc  # noqa: E402

from cir.combiner import Combiner  # noqa: E402
from cir.data import Query  # noqa: E402
from cir.retrieve import fuse_scores, mask_references, retrieve_chunked, topk  # noqa: E402


def _unit(x):
    x = np.asarray(x, np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_forward_shapes_unit_norm_and_gate():
    torch.manual_seed(0)
    m = Combiner(dim=16, hidden=8).eval()
    r, t = torch.nn.functional.normalize(torch.randn(5, 16), dim=-1), torch.nn.functional.normalize(torch.randn(5, 16), dim=-1)
    q, lam = m(r, t, return_gate=True)
    assert q.shape == (5, 16) and lam.shape == (5,)
    torch.testing.assert_close(q.norm(dim=-1), torch.ones(5))
    assert ((lam > 0) & (lam < 1)).all()
    out = m.encode_queries(r.numpy() * 3.0, t.numpy(), batch=2)  # rows re-normalised, batched
    assert out.dtype == np.float32 and out.shape == (5, 16)
    np.testing.assert_allclose(out, q.detach().numpy(), rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        m.encode_queries(np.ones((2, 16)), np.ones((3, 16)))


def test_param_count_under_budget():
    m = Combiner(dim=1152, hidden=2048)
    d, h = 1152, 2048
    expected = 2 * (d * h + h) + (2 * h * 2 * h + 2 * h) + (2 * h * d + d) + (2 * h * h + h) + (h + 1)
    assert m.count_params() == expected
    assert m.count_params() < 50_000_000


def test_save_load_roundtrip(tmp_path):
    torch.manual_seed(1)
    m = Combiner(dim=16, hidden=8, dropout=0.2)
    path = m.save(tmp_path / "sub" / "c.pt", {"best_epoch": 3, "metrics": {"R@1": 1.5}})
    m2 = Combiner.load(path)
    assert m2.config() == {"dim": 16, "hidden": 8, "dropout": 0.2}
    assert m2.meta["best_epoch"] == 3 and not m2.training
    r, t = _unit(np.random.default_rng(0).standard_normal((7, 16))), _unit(np.random.default_rng(1).standard_normal((7, 16)))
    np.testing.assert_array_equal(m.encode_queries(r, t), m2.encode_queries(r, t))


def test_split_by_reference_no_leak():
    qs = [Query(f"q{i}", "t", [f"img{i % 37}"]) for i in range(400)]
    tr, dev = tc.split_by_reference(qs, 0.05, seed=0)
    assert sorted(tr + dev) == list(range(400)) and 20 <= len(dev) < 40
    assert not {qs[i].ref_ids[0] for i in tr} & {qs[i].ref_ids[0] for i in dev}
    assert tc.split_by_reference(qs, 0.05, seed=0) == (tr, dev)  # deterministic
    assert tc.split_by_reference(qs, 0.0, seed=0) == (list(range(400)), [])


def _synthetic(n_gal=120, n_q=1200, d=24, seed=0):
    """target = ref + an edit that the instruction encodes through a fixed random rotation."""
    rng = np.random.default_rng(seed)
    G = _unit(rng.standard_normal((n_gal, d)))
    P = np.linalg.qr(rng.standard_normal((d, d)))[0].astype(np.float32)
    ids = [f"img{j}" for j in range(n_gal)]
    queries, gt, instr, txt = [], {}, {}, {}
    for i in range(n_q):
        a, b = rng.choice(n_gal, 2, replace=False)
        qid = f"q{i}"
        queries.append(Query(qid, f"edit {i}", [ids[a]]))
        gt[qid] = [ids[b]]
        instr[qid] = _unit((G[b] - G[a]) @ P.T + 0.05 * rng.standard_normal(d))
        txt[qid] = f"edit {i}"
    queries.append(Query("qmiss", "x", ["nope"]))  # dropped: reference not in the gallery
    gt["qmiss"] = [ids[0]]
    return G, ids, queries, gt, instr, txt


def test_train_improves_r1_over_random():
    G, ids, queries, gt, instr, txt = _synthetic()
    ts, drop = tc.build_train_set(queries, gt, ids, G, instr, txt)
    assert drop["missing_image"] == 1 and len(ts.queries) == 1200
    assert all(ts.gallery_ids[ts.mask[i][0]] == q.ref_ids[0] for i, q in enumerate(ts.queries))
    tr, dev = tc.split_by_reference(ts.queries, 0.1, seed=0)
    dev_eval = ts.subset(dev).as_eval()
    torch.manual_seed(0)
    model = Combiner(dim=G.shape[1], hidden=64, dropout=0.1)
    before = tc.eval_queries(model.encode_queries(dev_eval.r, dev_eval.t), dev_eval)["R@1"]
    res = tc.train(model, ts.subset(tr), {"train-dev": tc.evaluator(dev_eval)}, epochs=25, lr=2e-3, wd=0.0,
                   batch=64, seed=0, device="cpu", verbose=False)
    after = res["best"]["train-dev"]["R@1"]
    assert res["history"][0]["epoch"] == 0 and len(res["history"]) == 26
    assert res["logit_scale"] <= 100.0 + 1e-3
    assert after > before + 20 and after > 30, (before, after)
    # the returned model holds the best epoch's weights
    again = tc.eval_queries(model.encode_queries(dev_eval.r, dev_eval.t), dev_eval)["R@1"]
    assert again == pytest.approx(after)


def test_fuse_scores_combiner_term_and_chunked():
    rng = np.random.default_rng(3)
    t, r, i, c, corpus = (_unit(rng.standard_normal((n, 8))) for n in (5, 5, 5, 5, 30))
    s = fuse_scores(t, r * 0.5, corpus, text_weight=1.0, image_weight=0.1, instr_emb=i, instr_weight=2.0,
                    comb_emb=c * 3.0, comb_weight=0.7)
    np.testing.assert_allclose(s, t @ corpus.T + 0.1 * r @ corpus.T + 2.0 * i @ corpus.T + 0.7 * c @ corpus.T,
                               rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(fuse_scores(t, r, corpus, comb_emb=c), fuse_scores(t, r, corpus))  # weight 0
    ids = [f"img{j}" for j in range(30)]
    qs = [Query(f"q{k}", "t", [ids[k]]) for k in range(5)]
    w = dict(text_weight=1.0, image_weight=0.1, instr_emb=i, instr_weight=2.0, comb_emb=c, comb_weight=0.7)
    full = mask_references(fuse_scores(t, r, corpus, **w), qs, ids)
    assert retrieve_chunked(t, r, corpus, qs, ids, k=7, chunk=2, **w)[0] == topk(full, ids, 7)[0]


# ----------------------------------------------------------------------------- run_pipeline integration

def _fake_root(tmp_path, monkeypatch, d=16, n_img=40, n_q=12):
    rng = np.random.default_rng(7)
    cb = tmp_path / "codabench"
    (cb / "public-inputs").mkdir(parents=True)
    ids = [f"cirr:img:dev-{j}-0-img0" for j in range(n_img)]
    with open(cb / "public-inputs" / "images.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "location"])
        w.writerows([i, f"dev/{j}.png"] for j, i in enumerate(ids))
    queries = [Query(f"cirr:val:q:{k}", f"make it {k} times redder", [ids[k]]) for k in range(n_q)]
    with open(cb / "public-inputs" / "queries.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["input_id", "instruction", "reference_image_id", "reference_image_id_2"])
        w.writerows([q.qid, q.text, q.ref_ids[0], ""] for q in queries)
    for name, val in (("CODABENCH", cb), ("CACHE", tmp_path / "cache"), ("OUTPUTS", tmp_path / "out"),
                      ("DATA", tmp_path / "data"), ("ROOT", tmp_path)):
        monkeypatch.setattr(rp, name, val)
    corpus = _unit(rng.standard_normal((n_img, d)))
    cfg = rp.load_config(rp.REPO / "configs" / "default.yaml")
    cfg = rp.apply_overrides(cfg, ["vlm.model_id=fake/vlm", "retriever.model_id=fake/siglip", "rerank.enabled=false",
                                   "fusion.text_weight=1.0", "fusion.image_weight=0.1",
                                   "fusion.instruction_weight=0.0", "rerank.top_k=0", "output.k=10"])
    p = rp.CachePaths(cfg, "public")
    p.index.parent.mkdir(parents=True)
    with open(p.index, "wb") as f:
        np.savez(f, ids=np.array(ids, dtype=str), emb=corpus.astype(np.float16))
    p.descriptions.parent.mkdir(parents=True)
    with open(p.descriptions, "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps({"qid": q.qid, "description": f"a photo {q.qid}", "model": "fake/vlm"}) + "\n")
    T = {q.qid: _unit(rng.standard_normal(d)) for q in queries}
    I = {q.qid: _unit(rng.standard_normal(d)) for q in queries}
    rp.save_emb(p.desc_emb, T, {q.qid: f"a photo {q.qid}" for q in queries})
    rp.save_emb(p.instr_emb, I, {q.qid: q.text for q in queries})
    torch.manual_seed(0)
    ck = Combiner(dim=d, hidden=8).save(rp.combiner_ckpt(cfg))
    _, corpus16 = rp.load_corpus_index(p.index, ids)  # float16 round trip, as the pipeline sees it
    return cfg, ids, queries, corpus16, T, I, ck


def test_pipeline_retrieve_with_combiner_matches_manual(tmp_path, monkeypatch):
    cfg, ids, queries, corpus, T, I, ck = _fake_root(tmp_path, monkeypatch)
    off_key = rp.fusion_key(cfg)
    cfg = rp.apply_overrides(cfg, ["combiner.enabled=true", "combiner.weight=0.8"])
    key = rp.fusion_key(cfg)
    assert key.startswith(off_key + "_cw0.8_c") and len(key) == len(off_key) + len("_cw0.8_c") + 10
    pipe = rp.Pipeline(cfg, "t", None, "cpu")
    pipe.run_retrieve()
    s1 = rp.load_stage1(pipe.paths.stage1)
    assert s1["fingerprint"]["combiner"] == rp.file_hash(ck) and s1["fusion"]["combiner_weight"] == 0.8

    qids = [q.qid for q in queries]
    Tm, Im = np.stack([T[q] for q in qids]), np.stack([I[q] for q in qids])
    R = rp.ref_embeddings(queries, ids, corpus)
    C = Combiner.load(ck).encode_queries(R, Im)
    manual = Tm @ corpus.T + 0.1 * _unit(R) @ corpus.T + 0.8 * C @ corpus.T  # instruction weight 0
    for r, q in enumerate(queries):
        row = manual[r].copy()
        row[ids.index(q.ref_ids[0])] = -np.inf
        order = np.argsort(-row, kind="stable")[:10]
        assert s1["results"][q.qid]["ids"] == [ids[j] for j in order]
        np.testing.assert_allclose(s1["results"][q.qid]["scores"], row[order], rtol=1e-5, atol=1e-5)

    # a retrained checkpoint (new bytes) gets a new stage-1 cache path
    torch.manual_seed(5)
    Combiner(dim=corpus.shape[1], hidden=8).save(ck)
    assert rp.fusion_key(cfg) != key
    # disabled -> the original path and no combiner term
    off = rp.apply_overrides(cfg, ["combiner.enabled=false"])
    assert rp.fusion_key(off) == off_key and rp.combiner_settings(off) == (0.0, None)


def test_pipeline_combiner_missing_checkpoint(tmp_path, monkeypatch):
    cfg, *_ = _fake_root(tmp_path, monkeypatch)
    cfg = rp.apply_overrides(cfg, ["combiner.enabled=true", "combiner.ckpt=nowhere/c.pt"])
    assert rp.combiner_ckpt(cfg) == tmp_path / "nowhere" / "c.pt"
    assert rp.fusion_key(cfg).endswith("_cmissing")
    with pytest.raises(SystemExit):
        rp.Pipeline(cfg, "t", None, "cpu").run_retrieve()


# ----------------------------------------------------------------------------- CLIs on synthetic files

def _write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def test_train_combiner_cli(tmp_path):
    G, ids, queries, gt, instr, txt = _synthetic(n_gal=80, n_q=400, d=16)
    queries = queries[:-1]
    ids = [f"cirr:img:train-{j}-0-img0" for j in range(len(ids))]
    ren = {f"img{j}": i for j, i in enumerate(ids)}
    p = {"train_index": tmp_path / "index_train.npz", "train_instr": tmp_path / "instr_emb_train.npy",
         "train_queries": tmp_path / "tq.csv", "train_gt": tmp_path / "tgt.csv",
         "val_index": tmp_path / "index_public.npz", "val_instr": tmp_path / "instr_emb_public.npy",
         "val_queries": tmp_path / "vq.csv", "val_images": tmp_path / "vi.csv",
         "val_official": tmp_path / "cap.rc2.val.json", "out": tmp_path / "comb" / "combiner.pt"}
    with open(p["train_index"], "wb") as f:
        np.savez(f, ids=np.array(ids, dtype=str), emb=G.astype(np.float16))
    _write_csv(p["train_queries"], ["input_id", "instruction", "reference_image_id", "reference_image_id_2"],
               [[q.qid, q.text, ren[q.ref_ids[0]], ""] for q in queries])
    _write_csv(p["train_gt"], ["query_index", "retrieved_image_id"], [[q.qid, ren[gt[q.qid][0]]] for q in queries])
    rp.save_emb(p["train_instr"], {q.qid: instr[q.qid] for q in queries}, txt)
    # val: the same gallery under dev ids, 60 queries, official json with img_set subsets
    vids = [i.replace("train-", "dev-") for i in ids]
    with open(p["val_index"], "wb") as f:
        np.savez(f, ids=np.array(vids, dtype=str), emb=G.astype(np.float16))
    _write_csv(p["val_images"], ["image_id", "location"], [[i, "x.png"] for i in vids])
    vq = queries[:60]
    _write_csv(p["val_queries"], ["input_id", "instruction", "reference_image_id", "reference_image_id_2"],
               [[f"cirr:val:q:{k}", q.text, vids[int(q.ref_ids[0][3:])], ""] for k, q in enumerate(vq)])
    rp.save_emb(p["val_instr"], {f"cirr:val:q:{k}": instr[q.qid] for k, q in enumerate(vq)},
                {f"cirr:val:q:{k}": q.text for k, q in enumerate(vq)})
    off = []
    for k, q in enumerate(vq):
        a, b = int(q.ref_ids[0][3:]), int(gt[q.qid][0][3:])
        mem = [vids[a][9:], vids[b][9:]] + [vids[(b + j) % 80][9:] for j in (1, 2, 3)]
        off.append({"pairid": k, "reference": vids[a][9:], "target_hard": vids[b][9:], "img_set": {"members": mem}})
    p["val_official"].write_text(json.dumps(off), encoding="utf-8")

    res = tc.main(["--epochs", "3", "--hidden", "32", "--batch", "64", "--lr", "1e-3", "--device", "cpu",
                   "--dev-frac", "0.1", "--select-on", "val"], paths=p)
    assert set(res["best"]) == {"train-dev", "val"} and "Rsub@1" in res["best"]["val"]
    side = json.loads(p["out"].with_suffix(".json").read_text(encoding="utf-8"))
    assert side["params"] == Combiner(dim=16, hidden=32).count_params()
    assert side["select_on"] == "val" and 1 <= side["best_epoch"] <= 3 and len(side["history"]) == 4
    assert side["n_val"] == 60 and side["final"] and "train_seconds" in side and "peak_gpu_mem_gb" in side
    m = Combiner.load(p["out"])
    assert m.meta["best_epoch"] == side["best_epoch"] and m.config()["hidden"] == 32


def test_embed_train_resolve_and_resume(tmp_path, monkeypatch):
    import embed_train as et
    from PIL import Image
    root = tmp_path / "imgs"
    (root / "train" / "3").mkdir(parents=True)
    Image.new("RGB", (4, 4), (255, 0, 0)).save(root / "train" / "3" / "a.jpg")
    Image.new("RGB", (4, 4), (0, 255, 0)).save(root / "train" / "3" / "b.png")
    Image.new("RGB", (4, 4), (0, 0, 255)).save(root / "train" / "3" / "c.webp")
    (root / "train" / "3" / "d.jpg").write_bytes(b"not an image")
    assert et.resolve_image(root, "train/3/a.png") == root / "train" / "3" / "a.jpg"
    assert et.resolve_image(root, "/train/3/b.png") == root / "train" / "3" / "b.png"
    assert et.resolve_image(root, "train/3/c.png") == root / "train" / "3" / "c.webp"
    assert et.resolve_image(root, "train/3/zzz.png") is None

    class FakeEnc:
        dim = 3
        calls = 0

        def encode_images(self, images, batch_size=64):
            FakeEnc.calls += len(images)
            return _unit(np.array([np.asarray(im, np.float32).mean((0, 1)) + 1 for im in images]))

    items = [(n, et.resolve_image(root, f"train/3/{n}.png")) for n in "abcd"]
    out = tmp_path / "cache" / "index_train.npz"
    st = et.embed_images(FakeEnc(), items[:2], out, batch_size=1, save_every=1, workers=2)
    assert st["n"] == 2 and FakeEnc.calls == 2
    st = et.embed_images(FakeEnc(), items, out, batch_size=2, save_every=1, workers=2)  # resumes from out
    assert st["n_new"] == 2 and st["n_unreadable"] == 1 and FakeEnc.calls == 3
    from cir.index import load_index
    got_ids, emb = load_index(out)
    assert got_ids == ["a", "b", "c"] and emb.shape == (3, 3)
    assert not out.with_name("index_train.partial.npz").exists()


def test_tune_fusion_combiner_grid(tmp_path, monkeypatch, capsys):
    import tune_fusion as tf
    cfg, ids, queries, corpus, T, I, ck = _fake_root(tmp_path, monkeypatch)
    monkeypatch.setattr(tf, "CODABENCH", rp.CODABENCH)
    _write_csv(rp.CODABENCH / "public-inputs" / "gt.csv", ["query_index", "retrieved_image_id"],
               [[q.qid, ids[(k + 1) % len(ids)]] for k, q in enumerate(queries)])
    R = rp.ref_embeddings(queries, ids, corpus)
    rp.save_emb(rp.CachePaths(cfg, "public").ref_emb, {q.qid: R[k] for k, q in enumerate(queries)}, {})
    ov = ["vlm.model_id=fake/vlm", "retriever.model_id=fake/siglip", "rerank.top_k=0", "output.k=10"]
    tf.main(["--override", *ov, "--image-weights", "0:0.1:0.1", "--instr-weights", "0:1:1",
             "--combiner-weights", "0:1:0.5"])
    out = capsys.readouterr().out
    assert out.count(" cw=") == 2 * 2 * 3 and "combiner.weight=" in out.split("best:")[1]
    # weight 0 rows equal the no-combiner rows
    tf.main(["--override", *ov, "--image-weights", "0:0.1:0.1", "--instr-weights", "0:1:1"])
    plain = capsys.readouterr().out
    rows = {ln.split(" cw=")[0].strip(): ln.split(" cw=0 ")[1].strip() for ln in out.splitlines() if " cw=0 " in ln}
    n = 0
    for ln in plain.splitlines():
        name = ln[:22].strip()
        if name in rows:
            assert ln[22:].strip() == rows[name]
            n += 1
    assert n == 4
