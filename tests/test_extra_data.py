"""Extra train sets: fetch_extra_data writers, multi-set embed_train and train_combiner (tiny fake sets, offline)."""
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import embed_train as et  # noqa: E402
import fetch_extra_data as fx  # noqa: E402
import run_pipeline as rp  # noqa: E402
import train_combiner as tc  # noqa: E402

from cir.combiner import Combiner  # noqa: E402
from cir.data import load_gt, load_image_index, load_queries  # noqa: E402

from tests.test_combiner import _synthetic, _unit, _write_csv  # noqa: E402


def _jpeg(color=(255, 0, 0)) -> bytes:
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(b, format="JPEG")
    return b.getvalue()


# ----------------------------------------------------------------------------- fetch_extra_data

def test_fiq_instruction_and_dedupe():
    assert fx.fiq_instruction(["is solid black with no sleeves.", " is black with straps "]) == \
        "is solid black with no sleeves and is black with straps"
    assert fx.fiq_instruction(["", " pink"]) == "pink" and fx.fiq_instruction(["", "  "]) == ""
    t = [fx.Triplet("a", "Red  dress", "b"), fx.Triplet("a", "red dress", "b"), fx.Triplet("a", "x", "a"),
         fx.Triplet("c", " ", "d"), fx.Triplet("a", "red dress", "c")]
    out, drop = fx.dedupe(t)
    assert [(x.ref, x.text, x.target) for x in out] == [("a", "Red dress", "b"), ("a", "red dress", "c")]
    assert drop == {"duplicate": 1, "ref_is_target": 1, "empty_text": 1}
    s = fx.sample(list(range(10)), 4, seed=0)
    assert len(s) == 4 and s == sorted(s) and s == fx.sample(list(range(10)), 4, seed=0)
    assert fx.sample([1, 2], None, 0) == [1, 2]


def _fake_fiq_zip(path: Path):
    caps = {
        "dress": [{"target": "T1", "candidate": "C1", "captions": ["is red.", "has sleeves"]},
                  {"target": "T1", "candidate": "C1", "captions": ["is red.", "has sleeves"]},   # duplicate
                  {"target": "T2", "candidate": "MISSING", "captions": ["is blue", "is long"]}],  # no image
        "shirt": [{"target": "T3", "candidate": "C3", "captions": ["has a collar", ""]}],
        "toptee": [{"target": "C1", "candidate": "T3", "captions": ["is pink", "is short"]}],
    }
    with zipfile.ZipFile(path, "w") as z:
        for c, rows in caps.items():
            z.writestr(f"{fx.FIQ_ROOT}/captions/cap.{c}.train.json", json.dumps(rows))
        for k in ("T1", "C1", "T2", "T3", "C3"):
            z.writestr(f"{fx.FIQ_ROOT}/images/{k}.jpg", _jpeg())


def test_fetch_fiq_from_local_zip(tmp_path):
    zp = tmp_path / "fiq.zip"
    _fake_fiq_zip(zp)
    out_csv, imgs = tmp_path / "extra" / "fiq", tmp_path / "imgs"
    st = fx.main(["--dataset", "fiq", "--out-images", str(imgs), "--source", str(zp), "--out-csv", str(out_csv)])
    assert st["n_queries"] == 3 and st["dropped_missing_image"] == 1 and st["dedupe"]["duplicate"] == 1
    qs = load_queries(out_csv / "queries.csv")
    gt = load_gt(out_csv / "gt.csv")
    index = dict(load_image_index(out_csv / "images.csv"))
    assert [q.qid for q in qs] == ["fiq:train:q:0", "fiq:train:q:1", "fiq:train:q:2"]
    assert qs[0].text == "is red and has sleeves" and qs[0].ref_ids == ["fiq:img:C1"]
    assert gt["fiq:train:q:0"] == ["fiq:img:T1"]
    assert qs[1].text == "has a collar"  # empty second caption
    assert set(index) == {"fiq:img:C1", "fiq:img:T1", "fiq:img:C3", "fiq:img:T3"}
    assert all((imgs / loc).exists() for loc in index.values())
    with open(out_csv / "queries.csv", encoding="utf-8") as f:
        assert next(csv.reader(f)) == ["input_id", "instruction", "reference_image_id", "reference_image_id_2"]
    # --max-triplets: a seeded subset; images already on disk are reused
    st = fx.main(["--dataset", "fiq", "--out-images", str(imgs), "--source", str(zp), "--out-csv", str(out_csv),
                  "--max-triplets", "2"])
    assert st["n_queries"] <= 2


def test_fetch_lasco_from_local_json_and_zip(tmp_path):
    rows = [{"qid": 1, "query-image": [11, "train2014/COCO_train2014_000000000011.jpg"], "query-text": "a dog",
             "target-image": [12, "train2014/COCO_train2014_000000000012.jpg"]},
            {"qid": 2, "query-image": [12, "train2014/COCO_train2014_000000000012.jpg"], "query-text": "no cat",
             "target-image": [13, "train2014/COCO_train2014_000000000013.jpg"]},  # 13 is not in the zip
            {"qid": 3, "query-image": [11, "train2014/COCO_train2014_000000000011.jpg"], "query-text": "",
             "target-image": [12, "train2014/COCO_train2014_000000000012.jpg"]}]
    ann = tmp_path / "lasco_train.json"
    ann.write_text(json.dumps(rows), encoding="utf-8")
    zp = tmp_path / "train2014.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for i in (11, 12):
            z.writestr(f"train2014/COCO_train2014_{i:012d}.jpg", _jpeg())
    out_csv = tmp_path / "lasco"
    st = fx.main(["--dataset", "lasco", "--out-images", str(tmp_path / "imgs"), "--source", str(ann),
                  "--coco-zip", str(zp), "--out-csv", str(out_csv)])
    assert st["n_queries"] == 1 and st["dedupe"]["empty_text"] == 1 and st["dropped_missing_image"] == 1
    q = load_queries(out_csv / "queries.csv")[0]
    assert (q.qid, q.text, q.ref_ids) == ("lasco:train:q:0", "a dog", ["lasco:img:11"])
    assert dict(load_image_index(out_csv / "images.csv"))["lasco:img:12"] == \
        "lasco/train2014/COCO_train2014_000000000012.jpg"


def test_megapairs_rows(tmp_path):
    rows = [{"query_texts": ["a", "b", "c"], "query_image": {"bytes": _jpeg(), "path": "000000001.jpg"},
             "target_image": {"bytes": _jpeg((0, 0, 255)), "path": "000000002.jpg"}, "negatives_paths": []},
            {"query_texts": [], "query_image": {"bytes": _jpeg(), "path": "000000003.jpg"},
             "target_image": {"bytes": _jpeg(), "path": "000000004.jpg"}, "negatives_paths": []}]
    t = fx.mp_rows_to_triplets(rows, shard=0, start=0, seed=0, texts_per_pair=1, out_images=tmp_path)
    assert len(t) == 1 and t[0].ref == "000000001" and t[0].target == "000000002" and t[0].text in "abc"
    assert (tmp_path / fx.mp_rel("000000001")).read_bytes() == rows[0]["query_image"]["bytes"]
    assert fx.mp_rel("000000002") == "megapairs/0000/000000002.jpg"
    t2 = fx.mp_rows_to_triplets(rows, shard=0, start=0, seed=0, texts_per_pair=1, out_images=tmp_path)
    assert t2[0].text == t[0].text  # deterministic
    assert len(fx.mp_rows_to_triplets(rows, 0, 0, 0, 5, tmp_path)) == 3


# ----------------------------------------------------------------------------- embed_train

def test_parse_named_and_set_paths(monkeypatch, tmp_path):
    assert et.parse_named(["/a/b", "fiq=D:/x=y", "extras=/e"], plain_key="cirr") == \
        {"cirr": "/a/b", "fiq": "D:/x=y", "extras": "/e"}
    with pytest.raises(SystemExit):
        et.parse_named(["nope"])
    roots = {"cirr": "/c", "extras": "/e", "fiq": "/f"}
    assert et.images_root_for("cirr", roots) == Path("/c") and et.images_root_for("fiq", roots) == Path("/f")
    assert et.images_root_for("lasco", roots) == Path("/e") and et.images_root_for("cirr", {"extras": "/e"}) is None
    monkeypatch.setattr(rp, "CACHE", tmp_path / "cache")
    cfg = rp.apply_overrides(rp.load_config(rp.REPO / "configs" / "default.yaml"), ["retriever.model_id=fake/sig"])
    assert et.set_cache(cfg, "cirr").index.name == "index_train.npz"
    assert et.set_cache(cfg, "cirr").instr_emb.name == "instr_emb_train.npy"
    assert et.set_cache(cfg, "fiq").index.name == "index_train_fiq.npz"
    assert et.set_cache(cfg, "fiq").instr_emb.name == "instr_emb_train_fiq.npy"
    assert et.set_csv_dir("cirr") == et.TRAIN_DIR and et.set_csv_dir("fiq") == et.EXTRA_DIR / "fiq"
    assert et.set_csv_dir("fiq", {"fiq": "/d"}) == Path("/d")


class _FakeEnc:
    dim = 3

    def __init__(self, *a, **k):
        self.device, self.dtype = "cpu", torch.float32

    def encode_images(self, images, batch_size=64):
        return _unit(np.array([np.asarray(im, np.float32).mean((0, 1)) + 1 for im in images]))

    def encode_texts(self, texts, batch_size=256):
        return _unit(np.array([[len(t), 1.0, 2.0] for t in texts], np.float32))


def _write_set(d: Path, img_root: Path, prefix: str, n_img: int, n_q: int, sub: str):
    from PIL import Image
    rng = np.random.default_rng(len(prefix))
    ids = [f"{prefix}:img:{j}" for j in range(n_img)]
    locs = [f"{sub}/{j}.jpg" for j in range(n_img)]
    for j, loc in enumerate(locs):
        (img_root / loc).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (4, 4), tuple(int(x) for x in rng.integers(0, 255, 3))).save(img_root / loc)
    _write_csv(d / "images.csv", ["image_id", "location"], list(zip(ids, locs)))
    qs = [[f"{prefix}:train:q:{k}", f"edit {k}" * (k % 3 + 1), ids[k % n_img], ""] for k in range(n_q)]
    _write_csv(d / "queries.csv", ["input_id", "instruction", "reference_image_id", "reference_image_id_2"], qs)
    _write_csv(d / "gt.csv", ["query_index", "retrieved_image_id"],
               [[q[0], ids[(k + 1) % n_img]] for k, q in enumerate(qs)])


def test_embed_train_multi_set(tmp_path, monkeypatch):
    import cir.index
    monkeypatch.setattr(rp, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(cir.index, "SigLIPEncoder", _FakeEnc)
    _write_set(tmp_path / "cirr_csv", tmp_path / "cirr_imgs", "cirr", 6, 8, "train/1")
    _write_set(tmp_path / "fiq_csv", tmp_path / "extra", "fiq", 5, 7, "fiq/images")
    _write_set(tmp_path / "lasco_csv", tmp_path / "extra", "lasco", 4, 5, "lasco/train2014")
    base = ["--override", "retriever.model_id=fake/sig", "--device", "cpu", "--batch-size", "2",
            "--data-dir", f"cirr={tmp_path / 'cirr_csv'}", f"fiq={tmp_path / 'fiq_csv'}",
            f"lasco={tmp_path / 'lasco_csv'}"]
    with pytest.raises(SystemExit):  # no root for the extras
        et.main(base + ["--train-sets", "cirr", "fiq", "--images-root", str(tmp_path / "cirr_imgs")])
    et.main(base + ["--train-sets", "cirr", "fiq", "lasco", "--images-root", str(tmp_path / "cirr_imgs"),
                    "--images-root", f"extras={tmp_path / 'extra'}"])
    from cir.index import load_index
    cache = tmp_path / "cache" / "fake__sig"
    for name, n_img, n_q in (("", 6, 8), ("_fiq", 5, 7), ("_lasco", 4, 5)):
        ids, emb = load_index(cache / f"index_train{name}.npz")
        assert len(ids) == n_img and emb.shape == (n_img, 3)
        rows, txt = rp.load_emb(cache / f"instr_emb_train{name}.npy")
        assert len(rows) == n_q
    ids, _ = load_index(cache / "index_train_fiq.npz")
    assert all(i.startswith("fiq:img:") for i in ids)
    # default (cirr only, plain root) still works and finds everything cached
    et.main(base + ["--images-root", str(tmp_path / "cirr_imgs")])


# ----------------------------------------------------------------------------- train_combiner

def _set(seed, prefix, n_gal=60, n_q=300, d=16):
    G, ids, queries, gt, instr, txt = _synthetic(n_gal=n_gal, n_q=n_q, d=d, seed=seed)
    ren = {i: f"{prefix}:img:{i}" for i in ids}
    from cir.data import Query
    qs = [Query(f"{prefix}:q:{q.qid}", q.text, [ren.get(r, r) for r in q.ref_ids]) for q in queries]
    gt2 = {f"{prefix}:q:{k}": [ren[x] for x in v] for k, v in gt.items()}
    ins = {f"{prefix}:q:{k}": v for k, v in instr.items()}
    tx = {f"{prefix}:q:{k}": v for k, v in txt.items()}
    return G, [ren[i] for i in ids], qs, gt2, ins, tx


def test_train_multi_set_per_set_gallery_and_weights():
    sets = []
    for seed, p, n_gal in ((0, "a", 60), (1, "b", 90)):
        G, ids, qs, gt, ins, tx = _set(seed, p, n_gal=n_gal)
        ts, _ = tc.build_train_set(qs, gt, ids, G, ins, tx)
        sets.append(ts)
    dev = sets[0].subset(range(250, 300)).as_eval()
    a, b = sets[0].subset(range(250)), sets[1]
    torch.manual_seed(0)
    m = Combiner(dim=16, hidden=32, dropout=0.0)
    res = tc.train(m, [a, b], {"train-dev": tc.evaluator(dev)}, epochs=3, lr=2e-3, wd=0.0, batch=64,
                   device="cpu", verbose=False)
    h = res["history"][1]
    assert len(h["loss_by_set"]) == 2 and all(x is not None for x in h["loss_by_set"])
    assert res["set_weights"] == pytest.approx([250 / 550, 300 / 550])
    # weight 0 -> that set is never drawn
    torch.manual_seed(0)
    res = tc.train(Combiner(dim=16, hidden=32), [a, b], {"train-dev": tc.evaluator(dev)}, epochs=1, batch=64,
                   device="cpu", verbose=False, set_weights=[1.0, 0.0])
    assert res["history"][1]["loss_by_set"][1] is None
    with pytest.raises(SystemExit):
        tc.train(Combiner(dim=16, hidden=32), [a, b], {"train-dev": tc.evaluator(dev)}, epochs=1,
                 device="cpu", verbose=False, set_weights=[1.0])
    # a one-element list trains exactly like the single set
    hist = []
    for ts in (a, [a]):
        torch.manual_seed(0)
        r = tc.train(Combiner(dim=16, hidden=32, dropout=0.0), ts, {"train-dev": tc.evaluator(dev)}, epochs=2,
                     lr=1e-3, batch=64, device="cpu", verbose=False)
        hist.append([x["loss"] for x in r["history"]])
    assert hist[0] == hist[1]


def test_drop_near_duplicates():
    rng = np.random.default_rng(0)
    val = _unit(rng.standard_normal((5, 8)))
    emb = _unit(np.concatenate([val[:2] + 1e-3, rng.standard_normal((6, 8))]))
    ids = [f"x{i}" for i in range(8)]
    kept, e, n = tc.drop_near_duplicates(ids, emb.astype(np.float16), val, 0.95, chunk=3)
    assert n == 2 and kept == ids[2:] and e.shape == (6, 8)
    assert tc.drop_near_duplicates(ids, emb, val, 0.0)[2] == 0


def test_train_combiner_cli_multi_set(tmp_path):
    d = 16
    p = {"out": tmp_path / "comb" / "combiner.pt", "sets": {}}
    for name, seed, prefix in (("cirr", 0, "cirr"), ("fiq", 3, "fiq"), ("lasco", 4, "lasco")):
        G, ids, qs, gt, ins, tx = _set(seed, prefix, n_gal=50, n_q=200, d=d)
        qs = qs[:-1]  # drop the synthetic 'missing' query
        sp = {"index": tmp_path / f"index_{name}.npz", "instr": tmp_path / f"instr_{name}.npy",
              "queries": tmp_path / name / "queries.csv", "gt": tmp_path / name / "gt.csv"}
        with open(sp["index"], "wb") as f:
            np.savez(f, ids=np.array(ids, dtype=str), emb=G.astype(np.float16))
        _write_csv(sp["queries"], ["input_id", "instruction", "reference_image_id", "reference_image_id_2"],
                   [[q.qid, q.text, q.ref_ids[0], ""] for q in qs])
        _write_csv(sp["gt"], ["query_index", "retrieved_image_id"], [[q.qid, gt[q.qid][0]] for q in qs])
        rp.save_emb(sp["instr"], {q.qid: ins[q.qid] for q in qs}, tx)
        if name == "cirr":
            p.update(train_index=sp["index"], train_instr=sp["instr"], train_queries=sp["queries"],
                     train_gt=sp["gt"], val_index=tmp_path / "none.npz")
            cirr_G = G
        else:
            p["sets"][name] = sp
    # val: fiq's first 3 gallery images duplicate val images -> dropped by the near-dup filter
    G_fiq = np.load(p["sets"]["fiq"]["index"])["emb"].astype(np.float32)
    vids = [f"cirr:img:dev-{j}" for j in range(20)]
    val_G = np.concatenate([G_fiq[:3], cirr_G[:17]])
    p.update(val_index=tmp_path / "index_public.npz", val_instr=tmp_path / "instr_pub.npy",
             val_queries=tmp_path / "vq.csv", val_images=tmp_path / "vi.csv", val_official=tmp_path / "off.json")
    with open(p["val_index"], "wb") as f:
        np.savez(f, ids=np.array(vids, dtype=str), emb=val_G.astype(np.float16))
    _write_csv(p["val_images"], ["image_id", "location"], [[i, "x.png"] for i in vids])
    _write_csv(p["val_queries"], ["input_id", "instruction", "reference_image_id", "reference_image_id_2"],
               [[f"cirr:val:q:{k}", f"v{k}", vids[k], ""] for k in range(10)])
    rp.save_emb(p["val_instr"], {f"cirr:val:q:{k}": _unit(np.ones(d) + k) for k in range(10)},
                {f"cirr:val:q:{k}": f"v{k}" for k in range(10)})
    p["val_official"].write_text(json.dumps([{"pairid": k, "reference": vids[k][9:], "target_hard": vids[k + 1][9:],
                                              "img_set": {"members": [vids[k][9:], vids[k + 1][9:]]}}
                                             for k in range(10)]), encoding="utf-8")
    common = ["--epochs", "2", "--hidden", "32", "--batch", "32", "--lr", "1e-3", "--device", "cpu",
              "--dev-frac", "0.1"]
    tc.main(common, paths=p)
    side1 = json.loads(p["out"].with_suffix(".json").read_text(encoding="utf-8"))
    tc.main(common + ["--train-sets", "cirr", "fiq", "lasco", "--set-weights", "cirr=2", "fiq=1", "lasco=1"],
                  paths=p)
    side = json.loads(p["out"].with_suffix(".json").read_text(encoding="utf-8"))
    assert set(side["train_sets"]) == {"cirr", "fiq", "lasco"}
    assert side["train_sets"]["cirr"]["weight"] == pytest.approx(0.5)
    assert side["dropped"]["fiq"]["near_dup_val_images"] == 3 and side["dropped"]["lasco"]["near_dup_val_images"] == 0
    assert side["train_sets"]["fiq"]["gallery_n"] == 47
    # train-dev comes from CIRR only and is identical with or without the extra sets
    assert side["n_train_dev"] == side1["n_train_dev"] > 0
    assert side["train_sets"]["cirr"]["n_train"] == side1["n_train"]
    # extras only: CIRR still provides train-dev
    tc.main(common + ["--train-sets", "fiq"], paths=p)
    side = json.loads(p["out"].with_suffix(".json").read_text(encoding="utf-8"))
    assert list(side["train_sets"]) == ["fiq"] and side["n_train_dev"] == side1["n_train_dev"]
    with pytest.raises(SystemExit):
        tc.main(common + ["--train-sets", "cirr", "fiq", "--set-weights", "1"], paths=p)


def test_ultraedit_filter_and_rows(tmp_path):
    import argparse
    a = argparse.Namespace(ue_min_dir=0.38, ue_min_img_sim=0.75, ue_max_img_sim=0.98, ue_keep_style=False)
    src = _jpeg()
    row = {"edit_prompt": "Replace the pizza with burgers", "clip_sim_dir": 0.4, "clip_sim_image": 0.85,
           "source_image": {"bytes": src, "path": "1_0.jpg"}, "edited_image": {"bytes": _jpeg((0, 9, 9)),
                                                                              "path": "1_1.jpg"}}
    rows = [row, {**row, "edited_image": {"bytes": _jpeg((9, 9, 0)), "path": "2_1.jpg"}, "edit_prompt": "Add a dog"},
            {**row, "clip_sim_dir": 0.2}, {**row, "clip_sim_image": 0.99},
            {**row, "edit_prompt": "Turn it into a watercolor painting"}]
    assert [fx.ue_keep(r, 0.38, 0.75, 0.98, False) for r in rows] == [True, True, False, False, False]
    assert fx.ue_keep(rows[4], 0.38, 0.75, 0.98, True)
    t = fx.ue_rows_to_triplets(rows, a, tmp_path)
    assert len(t) == 2 and t[0].ref == t[1].ref and t[0].ref.startswith("s")  # same source bytes -> one id
    assert (t[0].target, t[1].target) == ("e1_1", "e2_1")
    assert (tmp_path / fx.ue_rel(t[0].ref)).read_bytes() == src
