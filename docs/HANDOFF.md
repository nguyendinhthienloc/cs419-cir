# Handoff: CS419 Composed Image Retrieval (state as of 2026-12-24)

**Now (2026-12-24): Codabench is closed (best logged private score 0.2258, s03). Report and code are due Dec 31.**

- **Report:** `report/main.tex` + `report/sections/`, ACM SIGIR format, complete draft. Build with `latexmk -pdf main.tex` in `report/` (writes `report/main.pdf`, git-ignored). Red `[...]` text marks what only the team can fill in: teammates, contributions, funding and competing interests, repository access.
- **Demo video:** `demo/video/simage.mp4`; how to rebuild it is in `demo/README.md`.
- **Final private rank: 13th of 17** (s03, 0.2258; first place 0.3063); final public rank 11th of 15 (0.7558). s02 was never submitted. Both phases closed on 2026-12-30 23:59 local, so no new scores are possible.
- §6 below is history: the PinPoint runs are done.

Tool/MCP setup: `docs/TOOLING.md`. Project rules: `CLAUDE.md`.

Read this first, then `docs/EXPERIMENTS.md` (every result, in order), `docs/ARCHITECTURE.md` (module contracts) and `docs/BONUS_PLAN.md`.

## 1. The task and the rules
- Codabench competition: https://www.codabench.org/competitions/18798/ . Public phase 31741 "Training - Public Test" = CIRR val (4,181 queries, 2,297 images). The private test is **PinPoint** (Pinterest, 110K corpus, multi-image queries).
- Limits: 5 submissions/day, 50 total; the phase ends Dec 30. Final submission Dec 23, report and code Dec 31.
- Submission: a ZIP with `submission.csv` at its root, header exactly `input_id,image_ids`, where `image_ids` is a JSON list of up to 50 gallery ids, best first. `cir/submission.py` writes and validates it.
- **Hard rules:**
  - open weights only;
  - **total ≤ 4B params** across all models (`cir/params.py`);
  - **never train or tune on PinPoint**; read its paper only.
  - Tuning on CIRR val (the public leaderboard set) has been done for fusion and re-rank weights, and is disclosed in EXPERIMENTS.md.
- The `overall_score` formula is undisclosed. It isn't a plain, geometric or harmonic mean of the 10 listed metrics. Our local metrics match Codabench's exactly, so tune locally and save submissions.
- **The user uploads submissions themselves.** Never submit without asking.

## 2. Where things live
| What | Where |
|---|---|
| Code (git) | `D:\CIR`, remote https://github.com/nguyendinhthienloc/cs419-cir (public since 2026-12-28; everything is on `main`). Guide for new teammates: `docs/START_HERE.md` |
| Private test inputs | `data/codabench/private-inputs/{queries,images}.csv` (committed): 7,635 queries (1,006 with 2 reference images), 109,600 images given as `https://i.pinimg.com/...jpg` URLs. No gt. |
| Drive root (`CIR_ROOT` on Colab) | https://drive.google.com/drive/folders/1HevlXMvcuNqs_JJlRdxoGS4PRnDQVJ8X , mounted as `/content/drive/MyDrive/cs419-cir` |
| Drive code zips | folder `code/` (https://drive.google.com/drive/folders/1h1oNsyeu0UYEXk4Z7kzRbobQMCIav8nh); latest is **cs419-cir-v15.zip** (https://drive.google.com/file/d/1Bdra1CfF64sPcSUsdoPYJl3jrYQT9iZc/view; commit 34f6646: PinPoint private split, missing-image placeholder, `CIR_IMAGE_ROOT`). PinPoint images: `data/pinpoint_images.zip` (7.04 GB, 109,598 of 109,600; 2 URLs return 403); unzip to `/content/pinpoint_images` and set `CIR_IMAGE_ROOT` to it. Build with `git archive --format=zip HEAD`, upload, unzip on Colab into `/content/vNN` |
| Caches (embeddings, rerank jsonl, combiner ckpts, fine-tuned models) | `$CIR_ROOT/cache/...` (`google__siglip2-so400m-patch14-384/`, `Qwen__Qwen2-VL-2B-Instruct/`, `combiner/`, `finetuned/bge-vl-{base,large}-cirr/`, `bge-vl-*-ft/`) |
| Outputs / submission zips | `$CIR_ROOT/outputs/<run>/submission.zip` |
| Extra train data CSVs | `$CIR_ROOT/data/extra/{fiq,lasco,ultraedit}` (images only on the Colab disk at `/content/extra`, lost on runtime reset) |
| CIRR train images | Colab `/content/cirr_train` (local disk, lost on reset); refetch with `scripts/fetch_cirr_train.py` (HF `pingzhili/nlvr2` parquet, ~3 min) |
| Research | `docs/research/cir_landscape_2026.md`, `docs/research/pinpoint_papers.md` |
| Bibliography | `docs/SOURCES.md`, `docs/references.bib`: **add every new model, dataset or paper there** |
| AI-usage log (required for the report) | `docs/AI_USAGE.md` |
| Bonus demo | `demo/app.py` + `demo/engine.py` (Gradio "Simage"), `docs/BONUS_PLAN.md` |

## 3. Machines
- **Colab Pro, NVIDIA L4 24 GB** (an A100 is rarely available). It is driven through the `colab-mcp` tools, which need the user's Chrome tab with the notebook open. Background jobs run with `nohup bash /content/<job>.sh > /content/logs/<job>.log 2>&1 &`, and are polled with short cells. Cells longer than ~25 min time out the MCP. Set `CIR_ROOT=/content/drive/MyDrive/cs419-cir`.
- **Local laptop:** Windows 11, RTX 5060 8 GB, venv `D:\CIR\.venv` (torch 2.11 cu128, transformers 5.27). **C: is nearly full: always set `HF_HOME=D:/CIR/cache/hf`.** Use `use_kernels=False` (no triton on Windows). Fine for smoke tests and small evals.
- Gemini (`agy`) reviews code (`docs/reviews/`); Claude subagents build.

## 4. Current best results (CIRR val, 4,181 queries)
| System | Params | R@1 | R@5 | R@10 | mAP@10 | Codabench |
|---|---|---|---|---|---|---|
| Qwen2-VL-2B caption + SigLIP2 block (caption 1, instr 3, Combiner 5) + BGE-VL-large-ft 1.25 + BGE-VL-base-ft 1.25, + Qwen2-VL top-20 re-rank w 0.5 | 3.958B | 58.77 | 86.06 | 92.75 | 70.49 | **0.7396 (2nd; 1st is 0.7589)** |
| Qwen3-VL-Embedding-2B + SigLIP block (instr 3, Combiner 5) + BGE-VL-ft ×2 (weights 1/1.5/1.5/1.5), no VLM | 3.877B | 59.17 | 86.99 | 92.85 | 70.78 | 0.7435 (Sub #6) |
| **Sub #10 (best, chosen for PinPoint):** Qwen3-Emb LoRA `llm-s1200` + 5-ep BGE-VL-large-ft + BGE-VL-base-ft (CIRR+FIQ) + SigLIP (0,0,3,5) + negation λ 0.5, weights 1/1.5/1.5/1.5 | 3.894B | **60.92** | **87.68** | **93.35** | **72.16** | **0.7558** |

Sub #10 weights on Drive (`cache/finetuned/` and `cache/combiner/`): [qwen3-vl-emb-2b-lora-llm-s1200](https://drive.google.com/drive/folders/1bKeX7AqL-kn7hrMIm3yJOTOPBPuWD8yq), [bge-vl-large-cirr](https://drive.google.com/drive/folders/1Ur904bPCevG_CYPuVUzAT59h8jg4ytx6), [bge-vl-base-cirr](https://drive.google.com/drive/folders/1Oq7yTwZ91OnvqxDKBThTHaXx2sdqrtPa), [combiner.pt](https://drive.google.com/file/d/1KIoUZ16RoNgrIDjLfVMPtrSBeq4gUl-M/view). **Caution:** `finetuned/qwen3-vl-emb-2b-lora/` (what the name `qwen3-vl-emb-2b-ft` loads) holds a *different* adapter; copy the `llm-s1200` files into it first.

Submission history and all ablations are in EXPERIMENTS.md ("Submission history", §7–17).

## 5. Findings that should drive the next steps
- **The biggest wins:** fine-tuning the BGE-VL retrievers on CIRR train (about +8–9 R@1 each), the trained Combiner head (+8), and adding Qwen3-VL-Embedding.
- **Extra data** (FashionIQ, LaSCo, UltraEdit) lifts the head alone by about +1.4 R@1 but ties in the full blend; LaSCo hurts. The data is kept for its likely PinPoint value. MegaPairs is gated on HF: it needs the **user** to accept its terms. Don't use the ungated repack to bypass that.
- **The re-rank margin cascade** (`scripts/eval_cascade.py`) matches full re-rank quality at ~50% of the VLM cost.
- **PinPoint lessons** (`pinpoint_papers.md`):
  - re-rank deeper (top 50) with PinPoint's "precise match" prompt;
  - lead with the caption on PinPoint;
  - our CIRR-tuned instruction weight may not transfer: tune fusion on FashionIQ val as a proxy;
  - multi-image: label `Image 1:/Image 2:`;
  - negation: subtract the "must-avoid" score.

## 6. PinPoint final run (done, kept for reference)
Public-phase scores do not carry over: each Codabench phase is scored on its own data, so a new `submission.csv` for the 7,635 PinPoint queries is needed.

Done (branch `pinpoint-private-split`; code zip v15 = 34f6646):
- `private` split in `run_pipeline.py` / `eval_retriever.py` (no gt → eval skipped).
- `cir/data.py:local_path()` maps URL locations to `<root>/<URL path>`; a missing file loads as a gray placeholder (logged).
- `CIR_IMAGE_ROOT` (or `eval_retriever.py --image-root`) reads images from local disk while `CIR_ROOT` stays on Drive.
- `scripts/fetch_pinpoint.py`: downloaded 109,598 / 109,600 images in 9.2 min (2 URLs return 403) → `data/pinpoint_images.zip` on Drive (7.04 GB).
- `scripts/embed_siglip_split.py`: SigLIP2 index + instruction/reference embeddings without VLM captions.
- `write_fused.py --split private --neg-lambda 0.5`: writes the Sub #10 recipe without gt.
- `cache/finetuned/qwen3-vl-emb-2b-lora/` now holds the `llm-s1200` adapter (old contents backed up to `qwen3-vl-emb-2b-lora-pre-s1200-bak/`).

Done on Colab (2026-12-21, L4): all four models' PinPoint caches are on Drive (`cache/<model>/index_private.npz`, `cq_emb_private.npy`; SigLIP `ref_emb_private.npy`, `instr_emb_private.npy`), so new fusion variants need only `write_fused.py` (minutes, CPU is fine). Restore after a reset: unzip the latest code zip and `data/pinpoint_images.zip` (only needed to re-embed).

Private systems (table in EXPERIMENTS.md §22; s02 was never uploaded):
- s01 `private-sub10`: Sub #10 recipe → `submission_private_s01-sub10_20261221-1155_34f6646.zip`.
- s02 `private-s02-noinstr`: same but `--siglip-weights 0,0,0,5` (drops the instruction term, which hurt FashionIQ val R@1 by 1.48 in §21; chosen before any PinPoint score) → `submission_private_s02-noinstr_20261221-1206_7e997f2.zip`. 89.6% same top-1 as s01.

Next:
1. Record the Codabench scores of s01/s02 in EXPERIMENTS.md §22. Do not pick among many variants by PinPoint score (that is tuning on the test set); any further variant must be justified without PinPoint labels and disclosed.
2. Report (due Dec 31): PinPoint section with system, offline indexing cost (110K images, 3 h 43 min on an L4), per-query latency, scores. Demo video (demo/README.md script).

Open questions: the pipeline masks each query's own reference image (CIRR rule); assumed right for PinPoint. Re-tuning fusion on FashionIQ val (not PinPoint) is optional if time allows.

Later: report and code due Dec 31; bonus demo (`demo/`, video).

## 7. Gotchas
- Drive uploads through the Drive connector take up to a minute to appear in Colab's FUSE mount; poll for the file before unzipping.
- On the Qwen2-VL processor, `max_pixels` only works when it is passed on **every** call (`QwenVLM.prepare` does this). Otherwise images become ~16K tokens.
- BGE-VL's remote code crashes on transformers 5.x; load it as a plain `CLIPModel` (eval_retriever does).
- Two GPU jobs at once on the L4 can OOM (it happened to the extra-data embedding). Run heavy jobs one at a time.
- When pointing the user to Drive files, give drive.google.com links, not `MyDrive/...` paths.
