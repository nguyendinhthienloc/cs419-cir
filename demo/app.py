"""Edit-to-Search: a Gradio shopping assistant on top of our composed image retrieval pipeline.

    python demo/app.py --lite --gallery cirr-val                    # 8 GB GPU: BGE-VL (+SigLIP2), no VLM
    python demo/app.py --full --gallery folder:/content/extra/fiq --share   # Colab: + Qwen2-VL caption & re-rank

Upload 1-2 reference images (or pick one from the gallery browser), type the edit, optionally list what to avoid,
and search. Clicking a result makes it the new reference (multi-turn refinement); the history panel keeps every
turn. All retrieval logic lives in demo/engine.py (see its docstring for the scoring formula).
"""
import argparse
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
             "fuse": "z-fuse scores", "negation": "negation (must-avoid)", "rank": "mask + top-k",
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


def build_ui(engine: "E.Engine", k_default: int = 12, n_browse: int = 48, seed: int = 0):
    import gradio as gr

    gal = engine.gallery
    rng = random.Random(seed)

    def sample_browse():
        ids = rng.sample(gal.ids, min(n_browse, len(gal)))
        return ids, [(_thumb(gal.get(i), 160), _short(i)) for i in ids]

    first_ids, first_items = sample_browse()

    with gr.Blocks(title="Edit-to-Search") as demo:
        gr.Markdown("## Edit-to-Search: find it, then tell us what to change\n"
                    "Pick or upload a reference, describe the edit (*same lamp but in brass*, *this dress without "
                    "sleeves*), and search. Click a result to refine from it.")
        refs_state = gr.State([None, None])     # gallery id per reference slot (None = uploaded image)
        results_state = gr.State([])            # ids in the result grid
        history_state = gr.State([])            # [{"ref": id or PIL, "text", "avoid", "top1"}]
        browse_state = gr.State(first_ids)
        # the edit text the detected box was computed from; a hidden Textbox (not a State) so it reaches run()
        # in the same browser snapshot as the box itself
        det_src = gr.Textbox("", visible=False)

        with gr.Row():
            with gr.Column(scale=2):
                with gr.Row():
                    ref1 = gr.Image(type="pil", label="Reference 1", height=220, sources=["upload", "clipboard"])
                    ref2 = gr.Image(type="pil", label="Reference 2 (optional)", height=220,
                                    sources=["upload", "clipboard"])
                text = gr.Textbox(label="Edit", placeholder="e.g. same dress but red, without sleeves (Enter = search)", lines=1)
                detected = gr.Textbox(label="Detected constraint (from 'without X' / 'no X' / 'not X'; editable)",
                                      placeholder="nothing detected")
                avoid = gr.Textbox(label="Must avoid (comma-separated)", placeholder="e.g. logo, stripes")
                with gr.Row():
                    mode = gr.Radio(engine.modes, value=engine.modes[-1], label="Mode",
                                    info="full = + VLM caption and re-rank" if len(engine.modes) > 1 else
                                    "start with --full for the VLM stages")
                    lam = gr.Slider(0, 2, value=engine.neg_lambda, step=0.05, label="Negation strength λ")
                    k = gr.Slider(4, 48, value=k_default, step=1, label="Results (K)")
                deep = gr.Checkbox(False, label=f"Deep search (Qwen3-VL-Reranker re-scores the top {engine.deep_k}; "
                                   "slower, usually better)", visible=engine.deep is not None)
                with gr.Row():
                    search_btn = gr.Button("Search", variant="primary")
                    reset_btn = gr.Button("New session")
                with gr.Accordion("Pick a reference from the gallery", open=True):
                    slot = gr.Radio(["Reference 1", "Reference 2"], value="Reference 1", label="Picked image goes to")
                    browse = gr.Gallery(value=first_items, columns=8, height=260, allow_preview=False,
                                        label=f"Gallery sample ({gal.name}, {len(gal)} images)")
                    shuffle = gr.Button("Show other images", size="sm")
            with gr.Column(scale=3):
                status = gr.Markdown("")
                caption = gr.Markdown("", visible=True)
                results = gr.Gallery(label="Results (click one to make it the new reference)", columns=4,
                                     height=520, allow_preview=False)
                with gr.Accordion("Latency and GPU memory", open=True):
                    stats = gr.Markdown("")
                with gr.Accordion("Session history", open=True):
                    history = gr.Gallery(label="References used, per turn (click to go back)", columns=6,
                                         height=170, allow_preview=False)
                    history_md = gr.Markdown("")

        # ---- callbacks
        def on_text(t):
            return ", ".join(E.extract_negations(t or "")), t or ""

        def on_browse(evt: gr.SelectData, ids, which, refs):
            i = ids[evt.index]
            refs = list(refs)
            s = 0 if which == "Reference 1" else 1
            refs[s] = i
            upd = gr.update(value=gal.get(i))
            return (upd, gr.update(), refs) if s == 0 else (gr.update(), upd, refs)

        def on_shuffle():
            ids, items = sample_browse()
            return ids, items

        def slot_cleared(s):
            def f(refs):
                refs = list(refs)
                refs[s] = None
                return refs
            return f

        def run(im1, im2, refs, t, det, src, av, md, lmb, kk, dp, hist):
            refs_in = []
            for im, rid in ((im1, refs[0]), (im2, refs[1])):
                if rid is not None:
                    refs_in.append(rid)
                elif im is not None:
                    refs_in.append(im)
            if not refs_in:
                raise gr.Error("Upload a reference image or pick one from the gallery first.")
            if (src or "") != (t or ""):        # box not yet refreshed for this text (fast Enter): recompute
                det = ", ".join(E.extract_negations(t or ""))
            phrases = E.parse_avoid(det) + [p for p in E.parse_avoid(av) if p not in E.parse_avoid(det)]
            try:
                res = engine.search(refs_in, t or "", avoid=phrases, k=int(kk), mode=md, neg_lambda=float(lmb),
                                    deep=bool(dp))
            except ValueError as e:
                raise gr.Error(str(e))
            items = []
            for h in res.results:
                cap = f"#{h.rank} · {h.score:.2f}"
                if h.rerank_score is not None:
                    cap += f" · {'RR' if res.deep else 'VLM'} {h.rerank_score:+.1f}"
                items.append((_thumb(gal.get(h.image_id)), cap + f" · {_short(h.image_id)}"))
            cap_md = (f"**Imagined target (VLM caption):** _{res.caption}_" if res.caption else
                      "_Lite mode: no VLM caption._")
            if res.avoid:
                cap_md += f"  \n**Avoiding:** {', '.join(res.avoid)} (λ = {float(lmb):g})"
            first = refs_in[0]
            hist = list(hist) + [{"ref": first, "text": t or "", "avoid": res.avoid,
                                  "top1": res.results[0].image_id if res.results else None,
                                  "mode": res.mode + (" + deep" if res.deep else ""),
                                  "ms": res.timings["total"]}]
            hist_items, hist_md = render_history(hist)
            msg = f"Turn {len(hist)}: {len(res.results)} results in {res.timings['total']:,.0f} ms."
            return (items, [h.image_id for h in res.results], cap_md, stats_markdown(res, engine), hist,
                    hist_items, hist_md, msg, det, t or "")

        def render_history(hist):
            items, rows = [], ["| turn | reference | edit | avoid | top-1 | mode | ms |", "|---|---|---|---|---|---|---:|"]
            def cell(x):  # one table row per turn
                return " ".join(str(x).split()).replace("|", "/")
            for n, h in enumerate(hist, 1):
                r = h["ref"]
                im = gal.get(r) if isinstance(r, str) else r
                items.append((_thumb(im, 160), f"T{n}: {cell(h['text'])[:40]}"))
                rows.append(f"| {n} | {_short(r) if isinstance(r, str) else 'upload'} | {cell(h['text'])} | "
                            f"{cell(', '.join(h['avoid']))} | {_short(h['top1']) if h['top1'] else ''} | {h['mode']} | "
                            f"{h['ms']:,.0f} |")
            return items, ("\n".join(rows) if hist else "")

        def on_result(evt: gr.SelectData, ids):
            i = ids[evt.index]
            return (gr.update(value=gal.get(i)), gr.update(value=None), [i, None], "", "",
                    f"Reference set to result #{evt.index + 1} ({_short(i)}). Type the next edit and search.")

        def on_history(evt: gr.SelectData, hist):
            r = hist[evt.index]["ref"]
            im = gal.get(r) if isinstance(r, str) else r
            return (gr.update(value=im), gr.update(value=None), [r if isinstance(r, str) else None, None],
                    hist[evt.index]["text"], f"Back to the reference of turn {evt.index + 1}.")

        def on_reset():
            return (None, None, [None, None], "", "", "", [], [], [], "", "", "", [], "New session.")

        text.change(on_text, text, [detected, det_src])
        browse.select(on_browse, [browse_state, slot, refs_state], [ref1, ref2, refs_state])
        shuffle.click(on_shuffle, None, [browse_state, browse])
        ref1.upload(slot_cleared(0), refs_state, refs_state)
        ref1.clear(slot_cleared(0), refs_state, refs_state)
        ref2.upload(slot_cleared(1), refs_state, refs_state)
        ref2.clear(slot_cleared(1), refs_state, refs_state)
        run_inputs = [ref1, ref2, refs_state, text, detected, det_src, avoid, mode, lam, k, deep, history_state]
        run_outputs = [results, results_state, caption, stats, history_state, history, history_md, status,
                       detected, det_src]
        search_btn.click(run, run_inputs, run_outputs)
        text.submit(run, run_inputs, run_outputs)
        results.select(on_result, results_state, [ref1, ref2, refs_state, text, detected, status])
        history.select(on_history, history_state, [ref1, ref2, refs_state, text, status])
        reset_btn.click(on_reset, None, [ref1, ref2, refs_state, text, detected, avoid, results_state,
                                         history_state, history, history_md, caption, stats, results, status])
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
    demo.queue(default_concurrency_limit=1).launch(share=a.share, server_name=a.host, server_port=a.port)


if __name__ == "__main__":
    main()
