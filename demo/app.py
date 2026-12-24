"""Simage: a Gradio shopping assistant on top of our composed image retrieval pipeline.

    python demo/app.py --lite --gallery cirr-val                    # 8 GB GPU: BGE-VL (+SigLIP2), no VLM
    python demo/app.py --full --gallery folder:/content/extra/fiq --share   # Colab: + Qwen2-VL caption & re-rank

Upload 1-2 reference images (or pick one from the gallery browser), type the edit, optionally list what to avoid,
and search. Clicking a result makes it the new reference (constraints carry over), or marks it "more / less like
this", which re-ranks the unseen images from cached embeddings. The history panel keeps every turn. All retrieval logic lives in demo/engine.py (see its docstring for the scoring formula).
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E  # noqa: E402

THUMB = 320


def _thumb(im, size: int = THUMB):
    im = im.copy()
    im.thumbnail((size, size))
    return im


def _short(image_id: str) -> str:
    return image_id.split(":")[-1].split("/")[-1]


def stats_markdown(res: "E.SearchResult", engine: "E.Engine") -> str:
    names = {"vlm_caption": "VLM target caption (HyDE)", "encode_query": "encode query (all towers)",
             "fuse": "z-fuse scores", "negation": "negation (must-avoid)",
             "feedback": "relevance feedback (cached embeddings)", "rank": "mask + top-k",
             "vlm_rerank": f"VLM yes/no re-rank (top {engine.rerank_k})",
             "deep_rerank": f"deep search: Qwen3-VL-Reranker (top {engine.deep_k})", "total": "**total**"}
    rows = ["| stage | ms | peak GPU GiB |", "|---|---:|---:|"]
    for k, v in res.timings.items():
        mem = res.peak_mem_gib.get(k)
        rows.append(f"| {names.get(k, k)} | {v:,.1f} | {'' if mem is None else f'{mem:.2f}'} |")
    i = engine.info
    tail = (f"\n\nMode **{res.mode}**{' + deep search' if res.deep else ''} on {i.get('gpu', i.get('device', '?'))}; gallery {i.get('gallery')} "
            f"({i.get('n_gallery')} images); {i.get('total_params', 0) / 1e9:.2f}B params loaded; "
            f"fusion weights {i.get('weights')}.")
    if res.peak_mem_gib:
        tail += f" Peak GPU memory during this search: **{res.peak_mem_gib['max']:.2f} GiB**."
    return "\n".join(rows) + tail


CSS = """#browse .grid-wrap, #results .grid-wrap, #history .grid-wrap {overflow-x: hidden}
#browse .grid-container, #history .grid-container {grid-template-columns: repeat(6, minmax(0, 1fr)) !important}
/* a click acts at once, so the last clicked position must not stay marked on the next page of results */
#results .thumbnail-item.selected:not(:hover), #history .thumbnail-item.selected:not(:hover) {
  --ring-color: var(--border-color-primary); border-color: var(--border-color-primary); filter: none}"""
CLICK = ["Refine from it", "More like this", "Less like this"]


def load_examples(gal: "E.Gallery") -> list[dict]:
    """[{"ref": gallery id, "text": edit}] from demo/examples.json, limited to images this gallery has."""
    f = Path(__file__).resolve().parent / "examples.json"
    rows = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
    return [r for r in rows if r["ref"] in gal.pos]


def build_ui(engine: "E.Engine", k_default: int = 12, n_browse: int = 24, seed: int = 0):
    import gradio as gr

    gal = engine.gallery
    rng = random.Random(seed)
    examples = load_examples(gal)

    def sample_browse():
        ids = rng.sample(gal.ids, min(n_browse, len(gal)))
        return ids, [(_thumb(gal.get(i), 160), None) for i in ids]

    first_ids, first_items = sample_browse()
    no_feedback = {"more": [], "less": [], "seen": []}

    with gr.Blocks(title="Simage") as demo:
        gr.Markdown("## Simage\nStart from one picture and branch out to similar real images that match your words.")
        refs_state = gr.State([None, None])     # gallery id per reference slot (None = uploaded image)
        results_state = gr.State([])            # ids in the result grid
        history_state = gr.State([])            # [{"ref": id or PIL, "text", "avoid", "top1", "action"}]
        fb_state = gr.State(no_feedback)        # marks for the current query, and the images already shown
        browse_state = gr.State(first_ids)
        # the edit text the detected box was computed from; a hidden Textbox (not a State) so it reaches run()
        # in the same browser snapshot as the box itself
        det_src = gr.Textbox("", visible=False)

        with gr.Row():
            with gr.Column(scale=2):
                with gr.Row():
                    ref1 = gr.Image(type="pil", label="Reference image", height=200, elem_id="ref1", sources=["upload", "clipboard"])
                    ref2 = gr.Image(type="pil", label="Second image (optional)", height=200, elem_id="ref2",
                                    sources=["upload", "clipboard"])
                text = gr.Textbox(label="What should change?", lines=1,
                                  placeholder="e.g. same dress but red, without sleeves")
                with gr.Row():
                    search_btn = gr.Button("Search", variant="primary")
                    reset_btn = gr.Button("New session")
                ex_btns = []
                if examples:
                    gr.Markdown("**Try an example**")
                    with gr.Row():
                        ex_btns = [gr.Button(e["text"], size="sm") for e in examples]
                with gr.Row():
                    detected = gr.Textbox(label="Avoid (read from your text)", placeholder="nothing detected")
                    avoid = gr.Textbox(label="Always avoid (kept for the whole session)", placeholder="e.g. logo, stripes")
                gr.Markdown(f"**Or pick a reference** ({len(gal):,} images)")
                browse = gr.Gallery(value=first_items, columns=6, height=300, allow_preview=False, elem_id="browse",
                                    show_label=False)
                with gr.Row():
                    slot = gr.Radio(["Reference image", "Second image"], value="Reference image", show_label=False,
                                    container=False)
                    shuffle = gr.Button("Show other images", size="sm")
                with gr.Accordion("Settings", open=False):
                    mode = gr.Radio(engine.modes, value=engine.modes[-1], label="Mode", visible=len(engine.modes) > 1,
                                    info="full = + VLM caption and re-rank")
                    deep = gr.Checkbox(False, label=f"Deep search: a re-ranker re-checks the top {engine.deep_k} "
                                       "(slower)", visible=engine.deep is not None)
                    lam = gr.Slider(0, 2, value=engine.neg_lambda, step=0.05, label="How strongly to avoid (λ)")
                    k = gr.Slider(4, 48, value=k_default, step=1, label="Results per page")
            with gr.Column(scale=3):
                status = gr.Markdown("Pick or upload a reference image to start.", elem_id="status")
                action = gr.Radio(CLICK, value=CLICK[0], label="Clicking a result means")
                results = gr.Gallery(show_label=False, columns=4, height="auto", allow_preview=False, elem_id="results")
                caption = gr.Markdown("")
                with gr.Accordion("Session history (click to go back)", open=True):
                    history = gr.Gallery(show_label=False, columns=6, height=150, allow_preview=False, elem_id="history")
                    history_md = gr.Markdown("")
                with gr.Accordion("Speed and memory", open=False):
                    stats = gr.Markdown("")

        # ---- callbacks
        def on_text(t):
            return ", ".join(E.parse_constraints(t or "")), t or ""

        def on_browse(evt: gr.SelectData, ids, which, refs):
            i = ids[evt.index]
            refs = list(refs)
            s = 0 if which == "Reference image" else 1
            refs[s] = i
            upd = gr.update(value=gal.get(i))
            return (upd, gr.update(), refs) if s == 0 else (gr.update(), upd, refs)

        def slot_cleared(s):
            def f(refs):
                refs = list(refs)
                refs[s] = None
                return refs
            return f

        def render_history(hist):
            items, rows = [], ["| turn | change | avoid | how | ms |", "|---|---|---|---|---:|"]

            def cell(x):  # one table row per turn
                return " ".join(str(x).split()).replace("|", "/")
            for n, h in enumerate(hist, 1):
                r = h["ref"]
                items.append((_thumb(gal.get(r) if isinstance(r, str) else r, 160), f"{n}: {cell(h['text'])[:40]}"))
                rows.append(f"| {n} | {cell(h['text'])} | {cell(', '.join(h['avoid']))} | {h['action']} | {h['ms']:,.0f} |")
            return items, ("\n".join(rows) if hist else "")

        def do_search(im1, im2, refs, t, det, src, av, md, lmb, kk, dp, hist, fb, act="search"):
            """One turn -> values for run_outputs."""
            refs_in = [rid if rid is not None else im for im, rid in ((im1, refs[0]), (im2, refs[1]))
                       if rid is not None or im is not None]
            if not refs_in:
                raise gr.Error("Upload a reference image or pick one from the gallery first.")
            if (src or "") != (t or ""):        # box not yet refreshed for this text (fast Enter): recompute
                det = ", ".join(E.parse_constraints(t or ""))
            phrases = E.parse_avoid(E.parse_avoid(det) + E.parse_avoid(av))
            earlier = [h["ref"] for h in hist if isinstance(h["ref"], str)]
            try:
                res = engine.search(refs_in, t or "", avoid=phrases, k=int(kk), mode=md, neg_lambda=float(lmb),
                                    deep=bool(dp), more=fb["more"], less=fb["less"], exclude=earlier + fb["seen"])
            except ValueError as e:
                raise gr.Error(str(e))
            items = []
            for h in res.results:
                cap = f"#{h.rank} · {h.score:.1f}"
                if h.rerank_score is not None:
                    cap += f" · re-rank {h.rerank_score:+.1f}"
                items.append((_thumb(gal.get(h.image_id)), cap))
            notes = []
            if res.caption:
                notes.append(f"**We are looking for:** {res.caption}")
            if res.avoid:
                notes.append(f"**Avoiding:** {', '.join(res.avoid)}")
            if res.more or res.less:
                notes.append(f"**Feedback:** {len(res.more)} more like this, {len(res.less)} less like this "
                             "(images you have already seen are hidden)")
            hist = list(hist) + [{"ref": refs_in[0], "text": t or "", "avoid": res.avoid, "action": act,
                                  "top1": res.results[0].image_id if res.results else None,
                                  "ms": res.timings["total"]}]
            shown = [h.image_id for h in res.results]
            fb = {"more": fb["more"], "less": fb["less"], "seen": fb["seen"] + shown}
            hist_items, hist_md = render_history(hist)
            msg = (f"Turn {len(hist)}: {len(shown)} results in {res.timings['total']:,.0f} ms." if shown else
                   "No unseen images left. Press Search to start this query again.")
            return (gr.update(value=items, selected_index=None), shown, "  \n".join(notes), stats_markdown(res, engine), hist, hist_items, hist_md, msg,
                    det, t or "", fb)

        def run(im1, im2, refs, t, det, src, av, md, lmb, kk, dp, hist):
            return do_search(im1, im2, refs, t, det, src, av, md, lmb, kk, dp, hist, no_feedback)

        def on_result(evt: gr.SelectData, act, ids, im1, im2, refs, t, det, src, av, md, lmb, kk, dp, hist, fb):
            """Refine: the image becomes the reference and constraints stay. More / less: re-rank the unseen images."""
            i = ids[evt.index]
            if act == CLICK[0]:
                keep = ", ".join(E.parse_avoid(E.parse_avoid(av) + E.parse_avoid(det)))
                skip = [gr.skip()] * 7
                return (gr.update(value=gal.get(i)), gr.update(value=None), [i, None], "", keep, *skip,
                        f"Now refining from result #{evt.index + 1}. What should change next?"
                        + (f" Still avoiding: {keep}." if keep else ""), "", "", no_feedback)
            key = "more" if act == CLICK[1] else "less"
            fb = {**fb, key: fb[key] + [i]}
            return (*[gr.skip()] * 5, *do_search(im1, im2, refs, t, det, src, av, md, lmb, kk, dp, hist, fb, act.lower()))

        def on_history(evt: gr.SelectData, hist):
            r = hist[evt.index]["ref"]
            return (gr.update(value=gal.get(r) if isinstance(r, str) else r), gr.update(value=None),
                    [r if isinstance(r, str) else None, None], hist[evt.index]["text"], hist[:evt.index],
                    f"Back to turn {evt.index + 1}. Press Search to run it again.")

        def on_reset():
            return (None, None, [None, None], "", "", "", [], [], [], "", "", "", [], no_feedback, CLICK[0],
                    "New session. Pick or upload a reference image to start.")

        quiet = dict(show_progress="hidden")                      # no spinners over the boxes the user types in
        busy = dict(show_progress="minimal", show_progress_on=status)
        text.change(on_text, text, [detected, det_src], **quiet)
        browse.select(on_browse, [browse_state, slot, refs_state], [ref1, ref2, refs_state], **quiet)
        shuffle.click(sample_browse, None, [browse_state, browse], **quiet)
        for im, s in ((ref1, 0), (ref2, 1)):
            im.upload(slot_cleared(s), refs_state, refs_state, **quiet)
            im.clear(slot_cleared(s), refs_state, refs_state, **quiet)
        run_inputs = [ref1, ref2, refs_state, text, detected, det_src, avoid, mode, lam, k, deep, history_state]
        run_outputs = [results, results_state, caption, stats, history_state, history, history_md, status,
                       detected, det_src, fb_state]
        search_btn.click(run, run_inputs, run_outputs, **busy)
        text.submit(run, run_inputs, run_outputs, **busy)
        for btn, ex in zip(ex_btns, examples):
            btn.click(lambda ex=ex: (gal.get(ex["ref"]), None, [ex["ref"], None], ex["text"], "", []), None,
                      [ref1, ref2, refs_state, text, avoid, history_state], **quiet).then(
                run, run_inputs, run_outputs, **busy)
        results.select(on_result, [action, results_state] + run_inputs + [fb_state],
                       [ref1, ref2, refs_state, text, avoid] + run_outputs, **busy)
        history.select(on_history, history_state, [ref1, ref2, refs_state, text, history_state, status], **quiet)
        reset_btn.click(on_reset, None, [ref1, ref2, refs_state, text, detected, avoid, results_state,
                                         history_state, history, history_md, caption, stats, results, fb_state,
                                         action, status], **quiet)
    return demo


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m = ap.add_mutually_exclusive_group()
    m.add_argument("--lite", action="store_true", help="BGE-VL (+SigLIP2) only, no VLM (default; fits 8 GB)")
    m.add_argument("--full", action="store_true", help="also load Qwen2-VL-2B: HyDE caption + yes/no re-rank")
    ap.add_argument("--gallery", default="cirr-val", help="cirr-val | folder:PATH")
    ap.add_argument("--gallery-limit", type=int, default=None, help="use only the first N gallery images")
    ap.add_argument("--bge", default="large,base", help="BGE-VL terms to load: large,base | base | large | none")
    ap.add_argument("--zero-shot", action="store_true", help="use the BAAI weights even if fine-tuned ones exist")
    ap.add_argument("--siglip", default=E.SIGLIP2, help="SigLIP model id, or none")
    ap.add_argument("--no-combiner", action="store_true", help="ignore the trained Combiner checkpoint")
    ap.add_argument("--vlm", default=E.VLM_ID)
    ap.add_argument("--qwen3-emb", action="store_true",
                    help="load Qwen3-VL-Embedding-2B (LoRA if present) in lite/no-VLM mode (Sub #7 stack)")
    ap.add_argument("--lambda", dest="neg_lambda", type=float, default=0.5, help="negation strength")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--rerank-k", type=int, default=20)
    ap.add_argument("--rerank-weight", type=float, default=0.5)
    ap.add_argument("--deep", action="store_true",
                    help="also load Qwen3-VL-Reranker-2B for the Deep search toggle (about 4.5 GB more GPU memory)")
    ap.add_argument("--deep-k", type=int, default=20)
    ap.add_argument("--deep-weight", type=float, default=1.0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--cache-dir", default=str(E.DEMO_CACHE))
    ap.add_argument("--share", action="store_true", help="public Gradio link (Colab)")
    ap.add_argument("--host", default=None, help="server name, e.g. 0.0.0.0")
    ap.add_argument("--port", type=int, default=None)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    bge = tuple(x for x in a.bge.split(",") if x and x != "none")
    cfg = E.EngineConfig(mode="full" if a.full else "lite", gallery=a.gallery, gallery_limit=a.gallery_limit,
                         bge=bge, zero_shot=a.zero_shot, siglip=a.siglip, combiner=not a.no_combiner,
                         vlm_id=a.vlm, qwen3_emb=a.qwen3_emb, neg_lambda=a.neg_lambda, rerank_k=a.rerank_k,
                         rerank_weight=a.rerank_weight, deep=a.deep, deep_k=a.deep_k,
                         deep_weight=a.deep_weight, device=a.device, cache_dir=a.cache_dir)
    engine = E.build_engine(cfg)
    demo = build_ui(engine, k_default=a.k)
    demo.queue(default_concurrency_limit=1).launch(css=CSS, share=a.share, server_name=a.host, server_port=a.port)


if __name__ == "__main__":
    main()
