# Codabench project: Composed Image Retrieval (CIR)

> **Continuing this project? Start with [docs/START_HERE.md](docs/START_HERE.md)** (Vietnamese): the task, progress, open work, every data/weights link, and a [Colab notebook](https://colab.research.google.com/github/nguyendinhthienloc/cs419-cir/blob/main/notebooks/team_start.ipynb) that goes from the shared data to a submission `.zip`.

Source: [CS419-Project-Description.pdf](docs/CS419-Project-Description.pdf) (CS419, 24APCS, Fall 2026).

## Task
- **Input:** a reference image (or several) plus a text modification query, e.g. "same dress but in red".
- **Output:** a ranked list of K image IDs (1 ≤ K ≤ 50).
- **Data:** CIRR (train + public test). PinPoint (Mahadev et al., 2026) is the **private test set and must NOT be used for training**. Any other publicly licensed dataset is allowed, but it must be declared in the report.
- **Metrics:** mAP@K and Recall@K for K = 1, 5, 10, 25, 50. The final aggregate is still "under discussion".

## Hard constraints
- Only open-source, open-weight models. **No proprietary APIs.**
- **The pipeline may have at most 4B parameters in total**, counting every neural model in it.
- Fully automatic inference: no human in the loop.
- Submissions only from the team captain's account. There are daily and overall submission limits.
- Predictions must come from the method described in the report, and a README must reproduce them.

## Grading
- 60% system performance: retrieval quality ranked against other teams, plus efficiency. Report peak memory, average latency per query, hardware used, and offline indexing cost separately.
- 40% report: originality and depth of analysis. The system should at least match the baselines.
- +20% bonus: a next step such as an MVP, a demo, a better re-ranker or query expansion, or a new use case.
- Disclose any AI tools you used.

## Timeline
| Date | Milestone |
|------|-----------|
| Nov 18, 2026 | Team captain registration (passed) |
| Nov 23, 2026 | Codabench server opened (passed) |
| **Dec 23, 2026** | **Final Codabench submission** |
| **Dec 31, 2026** | **Technical report + source code** |

## Link to the seminar (worth exploring)
HyDE's idea of generating the target and then searching with it carries over to CIR. Training-free zero-shot CIR methods such as CIReVL (Karthik et al., ICLR 2024) caption the reference image, ask an LLM to rewrite that caption with the modification text into a **description of the target image**, and retrieve with CLIP text-to-image. The generated caption plays the role of HyDE's hypothetical document. Check the parameter count of the captioner + LLM + CLIP against the 4B cap.

## Status
- Codabench: https://www.codabench.org/competitions/18798/ . Public phase (CIRR val): best **0.7558** (Sub #10). Private phase (PinPoint): best score **0.2258** (s03, 13th of 17). Codabench closed on Dec 30.
- Current state and next steps: [docs/HANDOFF.md](docs/HANDOFF.md). Every result: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Repository layout
| Path | Contents |
|---|---|
| `cir/` | Pipeline package: data, index, retrieve, combiner, querygen, rerank, metrics, submission, config |
| `scripts/` | CLIs: data fetch (`fetch_*`), pipeline (`run_pipeline`), per-model embedding (`eval_retriever`), training (`finetune_*`, `train_combiner`, `embed_train`), fusion (`fuse_extra`, `tune_fusion`, `write_fused`, `rerank_fused`), evals (`eval_negation`, `eval_cascade`) |
| `configs/default.yaml` | Pipeline settings (models, fusion weights, split) |
| `data/codabench/` | Codabench CSVs: `public-inputs/` (CIRR val), `private-inputs/` (PinPoint, image URLs), `train-data/` (CIRR train + gt). Downloaded zips sit here too (git-ignored) |
| `tests/` | pytest suite |
| `demo/` | Simage bonus demo (`app.py`, `engine.py`) |
| `notebooks/team_start.ipynb` | For teammates: shared Drive data → train → submission zip |
| `notebooks/colab_run.ipynb` | End-to-end Colab run with data on Google Drive |
| `report/` | LaTeX report (`main.tex`, `sections/`); build with `latexmk` |
| `docs/` | Handoff, experiments, architecture, sources, AI-use log, research notes, reviews, course brief |

Large files (images, caches, checkpoints, outputs) live on Google Drive under `$CIR_ROOT`, not in git. Set `CIR_ROOT` to the Drive folder on Colab and `CIR_IMAGE_ROOT` to a local image folder (see `cir/config.py`).

## Install
Python 3.12 and an NVIDIA GPU are recommended (we used a 23 GB L4 for the full runs; 8 GB is enough for the demo).
```bash
git clone https://github.com/nguyendinhthienloc/cs419-cir.git && cd cs419-cir
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                              # no model downloads
python scripts/fetch_data.py           # CIRR val images and public answers, about 230 MB
```
Data, caches and outputs go under the repository unless `CIR_ROOT` is set. In the commands below, `CIR_ROOT` must be set: `export CIR_ROOT=$PWD`.

**Weights.** The pretrained models download from Hugging Face. Our fine-tuned weights are not public at the moment, so train them first with the next section. Without them, `python scripts/eval_retriever.py --model bge-vl-large` (or `bge-vl-base`, `qwen3-vl-emb-2b`) reproduces the zero-shot rows of the report.

## Train the components
Times are for one L4. Checkpoints are selected on 5% of CIRR train, except the LoRA step noted below. One seed; small differences from our numbers are expected.
```bash
python scripts/fetch_cirr_train.py --out data/cirr_train --tmp data/nlvr2_tmp
python scripts/fetch_extra_data.py --dataset fiq --out-images data/extra_images

# Combiner (frozen SigLIP2 features)
python scripts/embed_siglip_split.py --split public
python scripts/embed_train.py --images-root data/cirr_train
python scripts/train_combiner.py

# BGE-VL-large: CIRR, 5 epochs, about 1 h 45 min
python scripts/finetune_bgevl.py --model BAAI/BGE-VL-large --train-images-root data/cirr_train \
  --epochs 5 --batch 64 --grad-ckpt
# BGE-VL-base: CIRR 0.7 + FashionIQ 0.3, 4 epochs, about 30 min
python scripts/finetune_bgevl.py --model BAAI/BGE-VL-base --train-images-root data/cirr_train \
  --train-sets cirr fiq --images-root fiq=data/extra_images --set-weights cirr=0.7 fiq=0.3 --epochs 4 --grad-ckpt
# Query-side LoRA for Qwen3-VL-Embedding-2B, about 2 h per epoch
python scripts/finetune_qwen3emb.py --train-images-root data/cirr_train --epochs 2 --eval-every 200 --resume
```
The submitted LoRA adapter (`llm-s1200`) is the state at step 1,200 of this 2-epoch run, taken from the training checkpoint. The script itself keeps the step with the best train-dev R@1 (step 800 in our run), so its default output differs slightly from the submitted adapter.

## Reproduce the best public result (Sub #10: CIRR val, Codabench 0.7558)
Needs the four trained components above. Leave `CIR_IMAGE_ROOT` unset. Expected: R@1 60.92, R@10 93.35, mAP@10 72.16 with our weights.
```bash
python scripts/embed_siglip_split.py --split public
for m in qwen3-vl-emb-2b-ft bge-vl-large-ft bge-vl-base-ft; do
  python scripts/eval_retriever.py --model $m --split public; done
python scripts/write_fused.py --split public --run public-sub10 --siglip-weights 0,0,3,5 \
  --extra qwen3-vl-emb-2b-ft bge-vl-large-ft bge-vl-base-ft --weights 1,1.5,1.5,1.5 --neg-lambda 0.5
```

## Reproduce the PinPoint submission (Sub #10 recipe)
```bash
python scripts/fetch_pinpoint.py                       # 109,600 images; 2 URLs return 403 (gray placeholders)
export CIR_IMAGE_ROOT=$CIR_ROOT/data/images   # where fetch_pinpoint.py saved them
# copy cache/finetuned/qwen3-vl-emb-2b-lora-llm-s1200/* into cache/finetuned/qwen3-vl-emb-2b-lora/
python scripts/embed_siglip_split.py --split private   # SigLIP2 index + instruction/reference embeddings
for m in qwen3-vl-emb-2b-ft bge-vl-large-ft bge-vl-base-ft; do
  python scripts/eval_retriever.py --model $m --split private; done
python scripts/write_fused.py --split private --run private-sub10 --siglip-weights 0,0,3,5 \
  --extra qwen3-vl-emb-2b-ft bge-vl-large-ft bge-vl-base-ft --weights 1,1.5,1.5,1.5 --neg-lambda 0.5
```

## Reproduce the best PinPoint submission (s03, best private score)
Same images and adapter as above; it needs only two of the retrievers, then a zero-shot re-ranker. 3.937B parameters with the vocabulary pruned (see EXPERIMENTS.md §22). As in our run, these commands prune only the re-ranker; the embedder runs with its full vocabulary, which gives the same vectors.
```bash
for m in qwen3-vl-emb-2b-ft bge-vl-base-ft; do
  python scripts/eval_retriever.py --model $m --split private; done
python scripts/write_fused.py --split private --run private-s03-stage1 --no-base \
  --extra qwen3-vl-emb-2b-ft bge-vl-base-ft --weights 1,1
python scripts/rerank_qwen3.py --run private-s03-stage1 --score --prune      # about 4 h on an L4; resumable
python scripts/rerank_qwen3.py --run private-s03-stage1 --write --out-run private-s03-optB
python scripts/prune_vocab_check.py                                          # compares pruned and full models on a sample
```
