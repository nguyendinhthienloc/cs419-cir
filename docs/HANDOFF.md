# Handoff: CS419 Composed Image Retrieval (state as of 2026-12-12)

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
| Code (git) | `D:\CIR`, remote https://github.com/nguyendinhthienloc/cs419-cir (private), branch `main` |
| Drive root (`CIR_ROOT` on Colab) | https://drive.google.com/drive/folders/1HevlXMvcuNqs_JJlRdxoGS4PRnDQVJ8X , mounted as `/content/drive/MyDrive/cs419-cir` |
| Drive code zips | folder `code/` (https://drive.google.com/drive/folders/1h1oNsyeu0UYEXk4Z7kzRbobQMCIav8nh); latest is **cs419-cir-v13.zip** (https://drive.google.com/file/d/1IFiTAzgLSrILDaxptftTCPojhkSeSbym/view). Build with `git archive --format=zip HEAD`, upload, unzip on Colab into `/content/vNN` |
| Caches (embeddings, rerank jsonl, combiner ckpts, fine-tuned models) | `$CIR_ROOT/cache/...` (`google__siglip2-so400m-patch14-384/`, `Qwen__Qwen2-VL-2B-Instruct/`, `combiner/`, `finetuned/bge-vl-{base,large}-cirr/`, `bge-vl-*-ft/`) |
| Outputs / submission zips | `$CIR_ROOT/outputs/<run>/submission.zip` |
| Extra train data CSVs | `$CIR_ROOT/data/extra/{fiq,lasco,ultraedit}` (images only on the Colab disk at `/content/extra`, lost on runtime reset) |
| CIRR train images | Colab `/content/cirr_train` (local disk, lost on reset); refetch with `scripts/fetch_cirr_train.py` (HF `pingzhili/nlvr2` parquet, ~3 min) |
| Research | `docs/research/cir_landscape_2026.md`, `docs/research/pinpoint_papers.md` |
| Bibliography | `docs/SOURCES.md`, `docs/references.bib`: **add every new model, dataset or paper there** |
| AI-usage log (required for the report) | `docs/AI_USAGE.md` |
| Bonus demo | `demo/app.py` + `demo/engine.py` (Gradio "Edit-to-Search"), `docs/BONUS_PLAN.md` |

## 3. Machines
- **Colab Pro, NVIDIA L4 24 GB** (an A100 is rarely available). It is driven through the `colab-mcp` tools, which need the user's Chrome tab with the notebook open. Background jobs run with `nohup bash /content/<job>.sh > /content/logs/<job>.log 2>&1 &`, and are polled with short cells. Cells longer than ~25 min time out the MCP. Set `CIR_ROOT=/content/drive/MyDrive/cs419-cir`.
- **Local laptop:** Windows 11, RTX 5060 8 GB, venv `D:\CIR\.venv` (torch 2.11 cu128, transformers 5.27). **C: is nearly full: always set `HF_HOME=D:/CIR/cache/hf`.** Use `use_kernels=False` (no triton on Windows). Fine for smoke tests and small evals.
- Gemini (`agy`) reviews code (`docs/reviews/`); Claude subagents build.

## 4. Current best results (CIRR val, 4,181 queries)
| System | Params | R@1 | R@5 | R@10 | mAP@10 | Codabench |
|---|---|---|---|---|---|---|
| Qwen2-VL-2B caption + SigLIP2 block (caption 1, instr 3, Combiner 5) + BGE-VL-large-ft 1.25 + BGE-VL-base-ft 1.25, + Qwen2-VL top-20 re-rank w 0.5 | 3.958B | 58.77 | 86.06 | 92.75 | 70.49 | **0.7396 (2nd; 1st is 0.7589)** |
| **Qwen3-VL-Embedding-2B + SigLIP block (instr 3, Combiner 5) + BGE-VL-ft ×2** (weights 1/1.5/1.5/1.5), no VLM | 3.877B | **59.17** | **86.99** | **92.85** | **70.78** | not submitted (`outputs/public-q3emb`, https://drive.google.com/drive/folders/1cOfFrm36lZrWLHfbXsfLp7HkU3SN1u3g) |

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

## 6. In progress / next
1. `scripts/finetune_qwen3emb.py`: query-side LoRA on Qwen3-VL-Embedding-2B against the frozen gallery (committed). Run it on the L4 and fold the result into the no-VLM system.
2. Decide the final architecture: the Qwen3-Emb system (cheaper, slightly better on CIRR) vs the Qwen2-VL caption + re-rank system (closer to PinPoint's best recipe). Consider PinPoint robustness, not just CIRR.
3. Re-tune the fusion weights on a non-leaderboard proxy (FashionIQ val) before the final PinPoint submission.
4. The bonus demo: finish `demo/`, record a 2–3 min video, and write up the cascade and negation results.
5. Prepare the PinPoint-phase pipeline:
   - multi-image queries (`reference_image_id_2`), which data.py already loads;
   - the 110K corpus: index chunking and memory;
   - test its mechanics only on the public PinPoint repo's format, never tuning on its labels.
6. Keep logging: EXPERIMENTS.md (results), AI_USAGE.md (who did what), SOURCES.md/references.bib (citations).

## 7. Gotchas
- Drive uploads through the Drive connector take up to a minute to appear in Colab's FUSE mount; poll for the file before unzipping.
- On the Qwen2-VL processor, `max_pixels` only works when it is passed on **every** call (`QwenVLM.prepare` does this). Otherwise images become ~16K tokens.
- BGE-VL's remote code crashes on transformers 5.x; load it as a plain `CLIPModel` (eval_retriever does).
- Two GPU jobs at once on the L4 can OOM (it happened to the extra-data embedding). Run heavy jobs one at a time.
- When pointing the user to Drive files, give drive.google.com links, not `MyDrive/...` paths.
