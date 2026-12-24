"""demo/engine.py with tiny fake encoders (no model download, no GPU)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demo"))
import engine as E  # noqa: E402

COLOURS = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255), "darkred": (140, 0, 0),
           "purple": (128, 0, 128), "yellow": (255, 255, 0), "white": (255, 255, 255)}
WORDS = {"red": [1, 0, 0], "green": [0, 1, 0], "blue": [0, 0, 1], "yellow": [1, 1, 0]}


def img(rgb):
    return Image.new("RGB", (8, 8), rgb)


def _img_vec(im):
    return np.asarray(im.convert("RGB"), np.float32).reshape(-1, 3).mean(0) / 255.0 + 0.05


def _txt_vec(t):
    v = np.full(3, 0.01, np.float32)
    for w in t.lower().replace(",", " ").split():
        v += np.asarray(WORDS.get(w, [0, 0, 0]), np.float32)
    return v


class FakeBGE:
    def __init__(self):
        self.calls = 0

    def encode_images(self, images, batch_size=64):
        self.calls += 1
        return E.l2n(np.stack([_img_vec(i) for i in images]))

    def encode_queries(self, images, texts):
        out = [_txt_vec(t) * 2 + (0 if im is None else _img_vec(im)) for im, t in zip(images, texts)]
        return E.l2n(np.stack(out))


class FakeSigLIP:
    def encode_images(self, images, batch_size=64):
        return E.l2n(np.stack([_img_vec(i) for i in images]))

    def encode_texts(self, texts, batch_size=128):
        return E.l2n(np.stack([_txt_vec(t) for t in texts]))


class FakeVLM:
    def __init__(self, favourite):
        self.favourite, self.seen = favourite, None

    def caption(self, refs, text):
        self.seen = len(refs)
        return "a blue square"

    def rerank(self, refs, text, cands, gallery):
        return [5.0 if c == self.favourite else 0.0 for c in cands]


@pytest.fixture
def gallery():
    return E.Gallery.from_images({k: img(v) for k, v in COLOURS.items()})


def make_engine(gallery, vlm=None, siglip=True, lam=0.5):
    bge = FakeBGE()
    G = bge.encode_images([gallery.get(i) for i in gallery.ids])
    terms = [E.BGETerm("bge-vl-base", bge, G, 1.0)]
    if siglip:
        s = FakeSigLIP()
        terms.insert(0, E.SigLIPTerm(s, s.encode_images([gallery.get(i) for i in gallery.ids]), 1.0,
                                     (1.0, 0.3, 3.0, 0.0)))
    return E.Engine(gallery, terms, vlm, neg_lambda=lam, rerank_k=4, rerank_weight=0.5)


# ----------------------------------------------------------------------------- negation parsing

@pytest.mark.parametrize("text,want", [
    ("this dress without sleeves", ["sleeves"]),
    ("same shirt but no logo and in blue", ["logo"]),
    ("make it longer, not red", ["red"]),
    ("it doesn't have a hood", ["hood"]),
    ("remove the dog without a leash, no people", ["leash", "people"]),
    ("same animal, no grass and not red", ["grass", "red"]),
    ("no", []),
    ("without  ", []),
    ("not.", []),
    ("make it blue", []),
    ("no change other than colour", []),
    ("", []),
])
def test_extract_negations(text, want):
    assert E.extract_negations(text) == want


def test_extract_negations_caps_words_and_dedups():
    assert E.extract_negations("no big shiny golden metal buttons; no big shiny golden") == ["big shiny golden"]


@pytest.mark.parametrize("text,want", [
    ("this dress without sleeves", ["sleeves"]),
    ("no chairs or tables present", ["chairs", "tables"]),
    ("Bigger dog, the photo is not black and white", ["black and white"]),
    ("Now only five TVs and they are not all the same", []),
    ("monkey is not sleeping it is sitting on a branch", ["sleeping"]),
    ("Church interior without people.", ["people"]),
    ("same shirt but no logo and in blue or green", ["logo"]),
    ("it doesn't have a hood, not red", ["hood", "red"]),
    ("make it blue", []), ("", []), (None, []),
])
def test_parse_constraints(text, want):
    assert E.parse_constraints(text) == want


def test_feedback_moves_similar_images(gallery):
    eng = make_engine(gallery, lam=0.0)
    ids = lambda **kw: [h.image_id for h in eng.search(["yellow"], "x", avoid="", k=6, **kw).results]  # noqa: E731
    base = ids()
    eng.fb_beta = eng.fb_gamma = 5.0
    assert ids(more=[], less=[]) == base                   # no marks: unchanged
    assert ids(more=["blue"], less=["red"]).index("darkred") >= base.index("darkred")
    assert ids(more=["blue"], less=["red"])[-1] in ("red", "darkred")
    res = eng.search(["yellow"], "x", avoid="", k=6, more=["red", "red"], exclude=["red"])
    assert res.results[0].image_id == "darkred" and res.more == ["red"] and "feedback" in res.timings


def test_parse_avoid():
    assert E.parse_avoid("Red, logo ;  stripes\nred") == ["red", "logo", "stripes"]
    assert E.parse_avoid(["a", " ", "a"]) == ["a"]
    assert E.parse_avoid(None) == [] and E.parse_avoid("") == []


def test_zscore_constant_is_zero():
    np.testing.assert_allclose(E.zscore(np.full(5, 3.0)), 0)
    z = E.zscore(np.array([1.0, 2.0, 3.0]))
    assert abs(z.mean()) < 1e-6 and abs(z.std() - 1) < 1e-5


# ----------------------------------------------------------------------------- search

def test_lite_search_basic(gallery):
    eng = make_engine(gallery)
    res = eng.search(["red"], "make it blue", k=3)
    ids = [h.image_id for h in res.results]
    assert len(ids) == 3 and ids[0] == "blue"
    assert "red" not in ids                               # gallery reference is never returned
    assert [h.rank for h in res.results] == [1, 2, 3]
    assert all(a.score >= b.score for a, b in zip(res.results, res.results[1:]))
    assert res.mode == "lite" and res.caption is None
    for st in ("encode_query", "fuse", "rank", "total"):
        assert st in res.timings and res.timings[st] >= 0
    results, timings = res                                # tuple-style unpacking
    assert results is res.results and timings is res.timings


def test_uploaded_image_is_not_excluded_and_exclude_works(gallery):
    eng = make_engine(gallery)
    ids = [h.image_id for h in eng.search([img(COLOURS["red"])], "red", k=7, avoid="").results]
    assert ids[0] in ("red", "darkred") and "red" in ids
    ids2 = [h.image_id for h in eng.search([img(COLOURS["red"])], "red", k=7, avoid="", exclude=["red"]).results]
    assert "red" not in ids2 and len(ids2) == 6


def test_k_larger_than_gallery(gallery):
    res = make_engine(gallery).search(["red"], "blue", k=50)
    assert len(res.results) == len(gallery) - 1


def test_negation_pushes_avoided_attribute_down(gallery):
    eng = make_engine(gallery, lam=2.0)
    base = [h.image_id for h in eng.search(["yellow"], "same colour", avoid="", k=6).results]
    neg = eng.search(["yellow"], "same colour", avoid="red", k=6)
    after = [h.image_id for h in neg.results]
    assert neg.avoid == ["red"] and "negation" in neg.timings
    for rid in ("red", "darkred"):
        assert after.index(rid) > base.index(rid)
    assert all(h.avoid_sim is not None for h in neg.results)


def test_negation_lambda_zero_is_noop(gallery):
    eng = make_engine(gallery)
    a = [h.image_id for h in eng.search(["yellow"], "x", avoid="red", neg_lambda=0.0, k=6).results]
    b = [h.image_id for h in eng.search(["yellow"], "x", avoid="", k=6).results]
    assert a == b


def test_auto_extracted_negation(gallery):
    eng = make_engine(gallery)
    res = eng.search(["yellow"], "similar but not red", k=3)
    assert res.avoid == ["red"]
    assert eng.search(["yellow"], "similar but not red", avoid=[], k=3).avoid == []


def test_negation_without_siglip_uses_bge_text(gallery):
    eng = make_engine(gallery, siglip=False, lam=2.0)
    after = [h.image_id for h in eng.search(["yellow"], "same", avoid="red", k=6).results]
    assert after.index("red") >= 3


def test_multi_image_bge_query_is_mean_of_pairs():
    bge = FakeBGE()
    t = E.BGETerm("b", bge, np.eye(3, dtype=np.float32), 1.0)
    a, b = img(COLOURS["red"]), img(COLOURS["blue"])
    q = t.query([a, b], "green")
    want = E.l2n(bge.encode_queries([a], ["green"])[0] + bge.encode_queries([b], ["green"])[0])
    np.testing.assert_allclose(q, want, atol=1e-6)


def test_multi_image_search_and_siglip_mean_ref(gallery):
    eng = make_engine(gallery)
    eng.terms[0].inw = 0.0                                 # the fake text tower would favour white for "same"
    res = eng.search(["red", "green"], "", k=6)
    ids = [h.image_id for h in res.results]
    assert "red" not in ids and "green" not in ids
    assert ids[0] == "yellow"                              # red + green


def test_errors(gallery):
    eng = make_engine(gallery)
    with pytest.raises(ValueError):
        eng.search([], "x")
    with pytest.raises(ValueError):
        eng.search(["red"], "x", mode="full")             # no VLM loaded
    with pytest.raises(KeyError):
        eng.search(["nope"], "x")
    with pytest.raises(ValueError):
        E.Engine(gallery, [E.BGETerm("b", FakeBGE(), np.zeros((2, 3)), 1.0)])


def test_full_mode_caption_and_rerank(gallery):
    vlm = FakeVLM(favourite=None)
    eng = make_engine(gallery, vlm=vlm)
    assert eng.modes == ["lite", "full"]
    lite = [h.image_id for h in eng.search(["red", "green"], "make it blue", k=4, avoid="").results]
    vlm.favourite = lite[2]                                # the re-ranker loves stage-1's #3
    res = eng.search(["red", "green"], "make it blue", k=4, mode="full", avoid="")
    assert res.caption == "a blue square" and vlm.seen == 2
    ids = [h.image_id for h in res.results]
    assert ids[0] == lite[2] and set(ids) == set(lite)
    assert "vlm_caption" in res.timings and "vlm_rerank" in res.timings
    assert all(h.rerank_score is not None for h in res.results)


def test_full_mode_rerank_only_head(gallery):
    vlm = FakeVLM(favourite="white")
    eng = make_engine(gallery, vlm=vlm)
    eng.rerank_k = 2
    res = eng.search(["red"], "make it blue", k=5, mode="full", avoid="")
    scored = [h for h in res.results if h.rerank_score is not None]
    assert len(scored) == 2
    assert [h.rank for h in scored] == [1, 2]              # re-ranked head stays above the tail


class FakeQwen3Reranker:
    """Qwen3VLReranker stand-in: inputs() records the call, score() favours one candidate."""

    def __init__(self, favourite):
        self.favourite, self.calls = favourite, []

    def inputs(self, text, refs, cands):
        self.calls.append((text, len(refs), len(cands)))
        return [c.getpixel((0, 0)) for c in cands]

    def score(self, enc):
        return [5.0 if px == COLOURS.get(self.favourite) else 0.0 for px in enc]


def test_deep_search_reranks_head(gallery):
    fake = FakeQwen3Reranker(favourite=None)
    eng = make_engine(gallery)
    eng.deep, eng.deep_k, eng.deep_weight = E.Qwen3RerankStage(fake, batch=3), 4, 100.0  # reranker decides
    lite = [h.image_id for h in eng.search(["red", "green"], "make it blue", k=4, avoid="").results]
    fake.favourite = lite[3]                               # the reranker loves stage-1's #4
    res = eng.search(["red", "green"], "make it blue", k=4, avoid="", deep=True)
    assert res.deep and "deep_rerank" in res.timings and "vlm_rerank" not in res.timings
    assert [h.image_id for h in res.results][0] == lite[3]
    assert fake.calls == [("make it blue", 2, 3), ("make it blue", 2, 1)]   # batches of 3, both refs passed
    assert all(h.rerank_score is not None for h in res.results)


def test_deep_search_replaces_vlm_rerank_and_needs_reranker(gallery):
    eng = make_engine(gallery, vlm=FakeVLM(favourite="white"))
    with pytest.raises(ValueError):
        eng.search(["red"], "blue", deep=True)
    eng.deep, eng.deep_k = E.Qwen3RerankStage(FakeQwen3Reranker("yellow")), 3
    res = eng.search(["red"], "make it blue", k=3, mode="full", avoid="", deep=True)
    assert res.caption == "a blue square" and "vlm_rerank" not in res.timings and "deep_rerank" in res.timings
    deep_lite = eng.search(["red"], "make it blue", k=3, avoid="", deep=True)  # same ranking: VLM re-rank skipped
    assert [h.image_id for h in res.results] == [h.image_id for h in deep_lite.results]


# ----------------------------------------------------------------------------- gallery + caching

def test_gallery_embeddings_cache_roundtrip(gallery, tmp_path):
    bge = FakeBGE()
    G1 = E.gallery_embeddings(gallery, "fake", bge.encode_images, None, {"m": 1}, tmp_path, batch=3,
                              log=lambda m: None)
    n = bge.calls
    assert n == 3 and G1.shape == (len(gallery), 3)
    G2 = E.gallery_embeddings(gallery, "fake", bge.encode_images, None, {"m": 1}, tmp_path, log=lambda m: None)
    assert bge.calls == n
    np.testing.assert_allclose(G1, G2, atol=1e-3)
    E.gallery_embeddings(gallery, "fake", bge.encode_images, None, {"m": 2}, tmp_path, log=lambda m: None)
    assert bge.calls > n                                  # changed settings -> rebuilt


def test_gallery_embeddings_from_pipeline_index_subset(gallery, tmp_path):
    ids = ["extra"] + list(reversed(gallery.ids))
    emb = np.random.default_rng(0).standard_normal((len(ids), 4)).astype(np.float16)
    idx = tmp_path / "index_public.npz"
    with open(idx, "wb") as f:
        np.savez(f, ids=np.array(ids), emb=emb)
    (tmp_path / "index_public.stats.json").write_text('{"settings": {"model_id": "x", "dtype": "torch.float16"}}')

    def boom(_):
        raise AssertionError("should not encode")
    G = E.gallery_embeddings(gallery, "fake", boom, idx, {"model_id": "x", "dtype": "torch.float32"},
                             tmp_path / "c", log=lambda m: None)
    want = E.l2n(emb.astype(np.float32)[[ids.index(i) for i in gallery.ids]])
    np.testing.assert_allclose(G, want, atol=1e-6)


def test_gallery_from_folder(tmp_path):
    (tmp_path / "sub").mkdir()
    img((1, 2, 3)).save(tmp_path / "b.png")
    img((4, 5, 6)).save(tmp_path / "sub" / "a.jpg")
    (tmp_path / "notes.txt").write_text("x")
    g = E.Gallery.from_folder(tmp_path)
    assert g.ids == ["b.png", "sub/a.jpg"]
    assert g.get("b.png").size == (8, 8)
    assert g.thumb("sub/a.jpg").endswith("a.jpg")
    assert E.Gallery.from_folder(tmp_path, limit=1).ids == ["b.png"]
    assert g.key != E.Gallery.from_folder(tmp_path, limit=1).key
    with pytest.raises(SystemExit):
        E.open_gallery("bogus")


def test_app_ui_builds_with_fake_engine(gallery):
    pytest.importorskip("gradio")
    import app  # demo/app.py
    eng = make_engine(gallery, vlm=FakeVLM("blue"))
    eng.info = {"gallery": "memory", "n_gallery": len(gallery), "total_params": 0, "weights": {}}
    demo = app.build_ui(eng, n_browse=4)
    assert demo is not None
    res = eng.search(["red"], "blue", k=3, mode="full", avoid="")
    md = app.stats_markdown(res, eng)
    assert "total" in md and "re-rank" in md
    eng.deep, eng.deep_k = E.Qwen3RerankStage(FakeQwen3Reranker("blue")), 3
    assert app.build_ui(eng, n_browse=4) is not None
    md = app.stats_markdown(eng.search(["red"], "blue", k=3, avoid="", deep=True), eng)
    assert "deep search" in md


def test_qwen3_emb_term_single_and_multi_image(gallery):
    class FakeQ3:
        def __init__(self):
            self.seen = []

        def encode_queries(self, refs, texts):  # same signature as eval_retriever.Qwen3VLEmbEncoder
            self.seen.append((refs, texts))
            return np.tile(np.array([[0.0, 0.0, 1.0]], np.float32), (len(texts), 1))

    q3 = FakeQ3()
    G = np.zeros((len(gallery), 3), np.float32)
    G[gallery.pos["blue"], 2] = 1.0
    term = E.Qwen3EmbTerm("qwen3-vl-emb-2b-ft", q3, G, weight=2.0)
    eng = E.Engine(gallery, [term], vlm=None, neg_lambda=0.0)
    r1 = eng.search(["red"], "make it blue", k=3, mode="lite", avoid="")
    assert r1.results[0].image_id == "blue"
    assert not isinstance(q3.seen[-1][0][0], list)  # single ref passed directly
    r2 = eng.search(["red", "green"], "combine", k=3, mode="lite", avoid="")
    assert r2.results[0].image_id == "blue"
    assert isinstance(q3.seen[-1][0][0], list) and len(q3.seen[-1][0][0]) == 2  # multi-image list passed natively
