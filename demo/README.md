# Simage demo (bonus)

A Gradio shopping assistant on top of our CIRR pipeline. Pick or upload a reference image, type the change you
want ("same lamp but in brass", "this dress without sleeves"), and get the top-K matches with their scores.
Click a result to make it the new reference and keep refining. The retrieval code is in `demo/engine.py`
(no Gradio), and the UI is in `demo/app.py`.

| | lite (`--lite`, default) | full (`--full`) |
|---|---|---|
| Score terms | BGE-VL-large + BGE-VL-base (fine-tuned if `$CIR_ROOT/cache/finetuned/bge-vl-*-cirr` exist, else BAAI zero-shot), plus a SigLIP2 block (instruction ×3, Combiner ×5 if `cache/combiner/.../combiner.pt` exists, else reference image ×0.3), each z-scored and weighted (§12–13 weights) | lite + the Qwen2-VL-2B **target caption** (HyDE) as a SigLIP2 text term (×1), and the VLM **yes/no re-rank** of the top 20 (weight 0.5) |
| GPU | about 3.5 GB (fits the 8 GB laptop GPU) | about 8–9 GB (Colab L4/T4/A100) |
| UI extras | | generated caption, per-stage latency (ms) and peak GPU memory |

Features:
- **Negation.** Each must-avoid phrase p subtracts λ·z(cos(text(p), image)) from the score. The text tower is
  SigLIP2's (or BGE-VL's when SigLIP is off), and λ defaults to 0.5 (slider). "without X", "no X", "not X" and
  "doesn't have X" in the edit are detected by a small regex and shown in an editable box.
- **Multi-image.** You can give two references. BGE-VL averages the (reference, edit) query embeddings, and SigLIP
  averages the reference image embeddings. In full mode the VLM sees both images, labelled "Image 1 (reference):"
  and "Image 2 (reference):".
- **Multi-turn.** Clicking a result makes it Reference 1. The history panel lists every turn (reference, edit,
  avoid, top-1, mode, ms), and clicking a history thumbnail goes back to that turn. Gallery images used as
  references are never returned.
- **Feedback.** "More like this" and "less like this" on a result re-score the unseen images from stored embeddings
  (no model runs). Simulated-user results: EXPERIMENTS.md §23.
- **Always avoid.** Constraints entered here stay active for the whole session.
- **Constraint parser.** The app uses `parse_constraints`; `extract_negations` is frozen because the submissions use it.
- **Galleries.** `--gallery cirr-val` loads the 2,297 CIRR val images from the HF parquet store
  (`$CIR_ROOT/data/hf/cirr_imgs`). It reuses the pipeline's cached gallery embeddings
  (`$CIR_ROOT/cache/<model>/index_public.npz`) when they exist. `--gallery folder:PATH` takes any image folder,
  searched recursively. The first run embeds the folder and saves the result to `demo/cache/<gallery>/<model>.npz`,
  and later runs load it.

## Run locally (Windows, 8 GB GPU)

```powershell
$env:HF_HOME = "D:/CIR/cache/hf"          # C: is full
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\fetch_data.py                            # first time: CIRR val images, about 230 MB
.venv\Scripts\python.exe demo\app.py --lite --gallery cirr-val           # http://127.0.0.1:7860
# smaller/faster variants
.venv\Scripts\python.exe demo\app.py --lite --gallery cirr-val --gallery-limit 200 --bge base --zero-shot --siglip none
.venv\Scripts\python.exe demo\app.py --lite --gallery folder:D:/photos/shop
```

Other flags are `--lambda 0.5`, `--k 12`, `--rerank-k 20`, `--rerank-weight 0.5`, `--no-combiner`,
`--siglip google/siglip-base-patch16-224` (a smaller tower) and `--port`/`--host`.
Python use:

```python
import sys; sys.path.insert(0, "demo")
import engine as E
eng = E.build_engine(E.EngineConfig(mode="lite", gallery="cirr-val"))
res = eng.search(["cirr:img:dev-244-0-img0"], "same but at night, no people", k=12)   # or PIL images
res.results[0].image_id, res.timings, res.avoid
```

## Run on Colab (public link)

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content
!git clone https://github.com/nguyendinhthienloc/cs419-cir.git CIR
%cd /content/CIR
!pip -q install -r requirements.txt
import os
os.environ['CIR_ROOT'] = '/content/drive/MyDrive/cs419-cir'   # holds data/, cache/ (incl. finetuned/, combiner/)
os.environ['HF_HOME'] = '/content/hf'
# full mode on CIRR val (uses the cached fine-tuned BGE-VL and SigLIP2 gallery embeddings)
!python demo/app.py --full --gallery cirr-val --share
# shop-like gallery: FashionIQ images (25K; the first run embeds them with all three towers, roughly 15–25 min on an L4; then cached)
!python demo/app.py --full --gallery folder:/content/extra/fiq --share
# + "Deep search" checkbox: Qwen3-VL-Reranker-2B re-scores the top 20 (the s03 re-rank; about 4.5 GB more GPU memory)
!python demo/app.py --qwen3-emb --deep --gallery cirr-val --share
```

The `*.gradio.live` link printed in the cell output is valid for 72 h. Keep the cell running while you use it.
If `demo/cache` should persist across sessions, add `--cache-dir $CIR_ROOT/demo_cache`.

## Tests and the cascade evaluation

```bash
pytest tests/test_demo_engine.py tests/test_eval_cascade.py -q     # tiny fakes, no downloads
CIR_ROOT=/content/drive/MyDrive/cs419-cir python scripts/eval_cascade.py   # -> outputs/cascade/{cascade.md,.csv,.json,.png}
```

`eval_cascade.py` re-ranks only the queries whose stage-1 top-1/top-2 margin is below τ, sweeps τ, and reports
R@1/R@5/mAP@10 against the fraction re-ranked and the estimated ms/query. It also reports a random gate that
re-ranks the same fraction, as a baseline. It runs entirely from cached files: the stage-1 lists and the
re-rank scores.

## Video

`demo/video/simage.mp4` (2 min 17 s, ElevenLabs narration, subtitles in the `.srt`) and
`simage_silent.mp4` (captions only). The closing line gives scores of 0.76 and 0.23: these belong to our larger
competition systems (Sub #10 and s03), not to the 0.78B app in the video. `scripts/film_demo.py` films the running app and edits the result:

```powershell
.venv\Scripts\python.exe demo\app.py --lite --gallery cirr-val --zero-shot --siglip google/siglip-base-patch16-224   # keep running
python scripts/film_demo.py --narrate elevenlabs --record --edit   # asks for the API key (hidden, never saved); finished lines are cached in outputs/voice
python scripts/film_demo.py --help                   # Windows voice, captions only, other voices
```

## Browser test

`python scripts/demo_browser.py` clicks through the running app (20 checks).

## Hosting

The app can be hosted: state is kept per user, and it runs without a GPU (about 2 s per search in the 0.78B lite
setup). It answers one search at a time (`default_concurrency_limit=1`). `--share` gives a public link for 72 h while
your computer runs. A permanent host needs the gallery images and cached embeddings next to the code. **Do not publish
the CIRR images:** they are web photos without a clear licence to redistribute. Use your own photos or an openly
licensed set with `--gallery folder:PATH`.

## Known limits

- Lite mode keeps the fusion weights that were tuned with the caption term, so they were never re-tuned for lite.
  Without a Combiner checkpoint, the SigLIP reference-image weight (0.3) is the untuned default.
- The negation term uses a bare text embedding of the phrase. CLIP-style text towers handle colours and objects
  well, but abstract attributes poorly. With a large λ it can also push down items that only share the category.
- If you type quickly right after clicking a result, the search can run with the previous edit text, because
  Gradio events are queued in order.
