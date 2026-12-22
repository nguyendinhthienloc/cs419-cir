# Edit-to-Search demo (bonus)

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
- **Galleries.** `--gallery cirr-val` loads the 2,297 CIRR val images from the HF parquet store
  (`$CIR_ROOT/data/hf/cirr_imgs`). It reuses the pipeline's cached gallery embeddings
  (`$CIR_ROOT/cache/<model>/index_public.npz`) when they exist. `--gallery folder:PATH` takes any image folder,
  searched recursively. The first run embeds the folder and saves the result to `demo/cache/<gallery>/<model>.npz`,
  and later runs load it.

## Run locally (Windows, 8 GB GPU)

```powershell
$env:HF_HOME = "D:/CIR/cache/hf"          # C: is full
.venv\Scripts\python.exe -m pip install -r requirements.txt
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
from google.colab import userdata   # private repo: GH_TOKEN Colab secret, as in notebooks/colab_run.ipynb
tok = userdata.get('GH_TOKEN').strip()
!git clone https://{tok}@github.com/nguyendinhthienloc/cs419-cir.git CIR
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

## Video script (2–3 min)

| # | time | shot | what to say / show |
|---|---|---|---|
| 1 | 0:00–0:15 | Title card, then the app in full mode on CIRR val | "Edit-to-Search: our composed image retrieval model as a shopping assistant. You show it something and tell it what to change." |
| 2 | 0:15–0:45 | Pick a gallery image (a dog on grass). Type "same dog but lying on a sofa". Search | Point at the **imagined target caption** (the HyDE step: how the system read the request), the top-12 grid with scores, and the latency table (caption, encode, re-rank, total, peak GiB). |
| 3 | 0:45–1:10 | Click result #3, then type "now with two dogs". Search, and do one more turn | Multi-turn refinement: each click becomes the new reference. Show the history panel and go back to turn 1 by clicking its thumbnail. |
| 4 | 1:10–1:35 | Type "this lamp without the shade" (or "a red car, not a sports car"). The detected constraint box fills in. Move λ from 0 to 1 and search again | The negation mechanism: results with the avoided attribute drop. Explain score −= λ·z(cos(text, image)). |
| 5 | 1:35–1:55 | Upload two images (a striped shirt and a plain dress) with "the pattern of image 1 on the shape of image 2" | Multi-image input. Both references go to the VLM, labelled Image 1 and Image 2. |
| 6 | 1:55–2:20 | Restart with `--gallery folder:/content/extra/fiq` (FashionIQ) and do one fashion query, e.g. "same dress, shorter and in blue" | A shop-like domain, same code. Any image folder works. |
| 7 | 2:20–2:45 | Switch to lite mode (or show the local 8 GB run). Then show `outputs/cascade/cascade.png` | Lite mode answers in about 0.1 s on a laptop GPU. The cascade plot shows R@1 against ms/query when only uncertain queries are re-ranked: most of the re-rank gain at a fraction of its cost. |
| 8 | 2:45–3:00 | Closing card: params (3.894B ≤ 4B), Codabench public 0.7558 (Sub #10) and the PinPoint score | Takeaways and what comes next. |

Record at 1080p with the browser zoomed to 90 %, and pre-warm each mode with one search so the first-call
model warm-up (about 1 s) is not in the shot.

## Known limits

- Lite mode keeps the fusion weights that were tuned with the caption term, so they were never re-tuned for lite.
  Without a Combiner checkpoint, the SigLIP reference-image weight (0.3) is the untuned default.
- The negation term uses a bare text embedding of the phrase. CLIP-style text towers handle colours and objects
  well, but abstract attributes poorly. With a large λ it can also push down items that only share the category.
- If you type quickly right after clicking a result, the search can run with the previous edit text, because
  Gradio events are queued in order.
