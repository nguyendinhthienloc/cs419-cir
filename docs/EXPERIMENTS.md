# Experiment log

Running record of decisions, runs and results, kept for the technical report. Newest entries go at the bottom of each section.
Sections 1–5 are training-free; trained components start in §6.

## 0. Setup (2026-12-11)

| Item | Value |
|---|---|
| Task data | Codabench `cirr-public-data.zip`: `public-inputs` = CIRR val (4,181 queries, 2,297 images, 0 multi-image queries), `train-data` = 28,225 CIRR train queries with gt |
| Image source | HF `royokong/cirr_imgs` (val split, 2,297 images; ids match the Codabench `images.csv` exactly) |
| Local labels | Official CIRR `cap.rc2.val.json` (public): gt + `img_set` subsets for Recall_subset |
| Compute | Google Colab Pro, NVIDIA **L4 (23 GB)**, torch 2.14 + cu130, transformers 5.27. Dev and smoke tests on a local RTX 5060 Laptop (8 GB) |
| Storage | Google Drive `MyDrive/cs419-cir/{data,cache,outputs}`; code in the GitHub repo `cs419-cir` (public since 2026-12-28) |

## 1. Method choice (2026-12-11)

Options considered, under a 4B total-parameter cap with no proprietary APIs:

1. **Training-free HyDE-style generation + retrieval + re-ranking (chosen).** A VLM sees the reference image and the instruction and writes a caption of the *target* image (the "hypothetical document"); a dual encoder retrieves with it; the same VLM re-ranks the top-k. This links to the HyDE seminar paper and CIReVL (ICLR 2024). No training means less overfitting to CIRR, which matters because the private test is PinPoint.
2. Fine-tune a CLIP combiner (CLIP4Cir style) on CIRR train. Rejected: training time, and likely poor transfer to PinPoint.
3. A hybrid of both. Rejected for time.

Candidate model stacks, with total parameters:

| Stack | Params | Note |
|---|---|---|
| **Qwen VLM (~2B) + SigLIP2-SO400M (1.14B)** | 3.27–3.35B | chosen: one VLM for captioning *and* re-ranking (re-ranking adds 0 params) |
| InternVL2.5-1B + Qwen2.5-1.5B + CLIP-L | 2.91B | classic CIReVL; the LLM never sees the image |
| Qwen2.5-VL-3B + CLIP-B/16 | 3.90B | too close to the cap; weak retriever |

Verified parameter counts (HF safetensors metadata; cross-checked by the Gemini review):
Qwen3-VL-2B-Instruct 2,127,532,032 · Qwen2-VL-2B-Instruct 2,208,985,600 · siglip2-so400m-patch14-384 1,136,008,498 · siglip-so400m-patch14-384 877,960,498. All Apache-2.0.

## 2. Offline index (Colab L4)

| Retriever | Images | Time | Peak GPU mem |
|---|---|---|---|
| SigLIP2-SO400M/14@384, bf16, batch 64 | 2,297 | 79 s encode (94 s including load), 34.6 ms/image | 3.60 GB |

## 3. VLM bake-off: 500 CIRR val queries (first 500 in `queries.csv`)

Fusion at its default, untuned values (text 1.0, ref-image 0.3, instruction 0), no re-ranking, greedy decoding, max_pixels 401,408, ≤ 30-word caption prompt.

| VLM | R@1 | R@5 | R@10 | R@50 | mAP@10 | Rsub@1 | querygen ms/q (L4, batch 16) | peak mem |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-2B-Instruct | 16.4 | 45.0 | 55.4 | 79.4 | 28.6 | 37.0 | 261 | 5.57 GiB |
| **Qwen2-VL-2B-Instruct** | **19.2** | **48.8** | **61.2** | **86.0** | **31.7** | **41.0** | n/a | n/a |

Observation: on 4 hand-checked smoke queries Qwen3-VL's captions *looked* better (it kept "three bottles"), but on 500 queries Qwen2-VL retrieves better. A small manual check isn't enough to choose; measure.

## 4. Fusion tuning (500 val queries, cached embeddings, `scripts/tune_fusion.py`)

score = 1.0·cos(caption, img) + iw·cos(reference image, img) + inw·cos(raw instruction, img). Selection metric = mean(R@1, R@5, R@10, Rsub@1).

| VLM | best iw | best inw | R@1 | R@5 | R@10 | Rsub@1 |
|---|---|---|---|---|---|---|
| Qwen3-VL-2B (grid iw 0–0.6, inw 0–0.4) | 0 | 0.4 (grid edge) | 27.2 | 55.4 | 67.4 | 49.8 |
| Qwen2-VL-2B (same grid) | 0 | 0.4 (grid edge) | 32.8 | 62.4 | 74.4 | 61.2 |
| Qwen2-VL-2B (wider grid, inw up to 1.5) | 0 | 1.5 (grid edge) | 41.4 | 71.2 | 79.8 | 69.2 |

| Qwen2-VL-2B (iw 0–0.1, inw 1–4) | **0.1** | **3.25** | **41.6** | **71.4** | **80.2** | 71.6 |

**Ablation: which signal does the work?** (Qwen2-VL captions, SigLIP2, 500 val queries, no re-ranking)

| Query representation | R@1 | R@5 | R@10 | Rsub@1 |
|---|---|---|---|---|
| Reference image only | 7.0 | 26.8 | 35.4 | 21.2 |
| Generated caption only (HyDE) | 23.6 | 55.6 | 66.0 | 51.8 |
| Raw instruction only | 36.4 | 63.0 | 73.4 | 72.8 |
| Instruction + 0.1·reference image (no VLM) | 40.2 | 66.8 | 76.2 | 71.8 |
| **Caption + 3.25·instruction + 0.1·reference image** | **41.6** | **71.4** | **80.2** | 71.6 |

Findings:
- On CIRR the **raw instruction alone is a strong query** for SigLIP2. CIRR instructions often describe the target directly ("show three bottles of soft drink"), a known text bias of the dataset. The HyDE caption on its own is weaker, because a 2B VLM's caption can drift or drop the edit.
- Caption + instruction beats either alone (+5.2 R@1, +6.8 R@10 over instruction only). The caption adds the content kept from the reference.
- Expect this to differ on PinPoint, where instructions are shorter edits ("add black stripes") and depend more on the reference. There the caption and image terms should matter more, so we keep both in the final system rather than dropping the VLM.
- **Reference-image similarity** helps only at a small weight (0.1 relative to text weights of 1 + 3.25) and hurts above ~0.15. CIRR's hard negatives are visually close to the reference, so pulling toward it favours them.
- Adding the **raw instruction embedding helps a lot**. The generated caption and the instruction complement each other: the caption carries what is kept from the reference, the instruction carries the change. This is like HyDE's finding that combining the hypothetical document with the original query beats either alone.
- Caveat: tuning is done on the same public split we report on (only 3 scalar weights; checked on the full 4,181 below). The private PinPoint test is untouched.

## 5. Full stage-1 run and first Codabench submissions (2026-12-11)

Qwen2-VL-2B captions + SigLIP2, fusion text 1.0 / image 0.1 / instruction 3.25, no re-ranking, all 4,181 public queries (L4):

| R@1 | R@5 | R@10 | R@25 | R@50 | mAP@10 | mAP@50 | Rsub@1 | Rsub@2 | Rsub@3 |
|---|---|---|---|---|---|---|---|---|---|
| 37.19 | 66.20 | 77.35 | 87.16 | 91.75 | 49.34 | 50.10 | 69.17 | 85.55 | 92.75 |

Efficiency (L4, bf16): caption generation 293 ms/query (batch 16, peak 5.6 GiB); SigLIP2 text encoding 3.4 ms/query; search 0.08 ms/query over 2,297 images; offline indexing 79 s.

| Submission | Result | Note |
|---|---|---|
| #1101294 | Failed | Scorer: "submission.csv must have exactly these columns in order: input_id, image_ids". We had guessed the format from `gt.csv` (one row per rank). The spec is on slide 10 of the project slides: one row per query, `image_ids` = JSON list, zipped with `submission.csv` at the root. Writer fixed (`fmt: codabench`). |
| #1101300 | **0.5417** (rank 11/11 on the public board; top 0.7589, most teams 0.70–0.73) | Same ranking as above. The "overall score" aggregate isn't published; it doesn't match simple means of our local metrics (mean R@K 0.719, mean mAP@K 0.469). |

Re-ranking trial (Qwen2-VL yes/no, top-20, 500 queries): about 5.4 s/query on the L4 (0.27 s per pair), more than 6 h for the full set, so too slow as is. Result pending.

## 6. Decision: add a small trained head (2026-12-11)

The leaderboard gap (0.54 vs 0.70–0.76) is far larger than what training-free tweaks typically give. Zero-shot CIR on CIRR plateaus around R@1 35–40, while supervised methods reach 50+. The brief allows training on CIRR train (provided in the Codabench bundle) and other declared public data. Training on PinPoint stays forbidden.

Plan: a CLIP4Cir-style **Combiner** on **frozen** SigLIP2 features (reference image emb + instruction emb → query emb), trained on CIRR train (28,225 triplets) with full-gallery InfoNCE, under 50M params. Its score is blended with the training-free HyDE score. Keeping the training-free branch should protect transfer to PinPoint, whose domain (products, home decor) differs from CIRR's NLVR2 natural images.

Train images: HF `clides/M-BEIR-CIRR-Images` (CIRR train images re-encoded as JPEG by M-BEIR, MIT; same file names as Codabench `train-data/images.csv`). Declared as external data. Model selection uses a held-out 5% of CIRR *train* (split by reference image), not the public val.

## 7. Trained Combiner head (CIRR train, frozen SigLIP2), 2026-12-11

Data: 16,939 CIRR train images from HF `pingzhili/nlvr2` (original NLVR2 images in parquet; the earlier per-file M-BEIR download hit HF 429 rate limits). 28,225 train triplets; 5% of them (1,413, split by reference image) held out as **train-dev** for epoch selection.
Embedding train images: 822 s on the L4 (shared with a re-ranking job), float16. Instructions: 82 s.

Combiner: 34.6M params; inputs = SigLIP2 ref-image emb + instruction emb; full-gallery InfoNCE, AdamW 1e-4, batch 256, 30 epochs, **130 s total training**, peak 1.09 GiB.

| Epoch | train-dev R@1 | val R@1 | val R@5 | val R@10 | val R@50 |
|---|---|---|---|---|---|
| 0 (untrained) | 8.1 | 15.7 | 42.3 | 55.9 | 81.0 |
| 1 | 22.2 | 39.7 | 70.5 | 80.3 | 94.6 |
| 7 (best on val, not used) | 25.4 | 45.2 | 75.5 | 84.3 | 96.2 |
| **14 (selected on train-dev)** | 26.2 | 43.6 | 74.5 | 84.1 | 96.3 |
| 30 | 26.5 | 43.9 | 74.1 | 83.9 | 96.1 |

The Combiner alone (R@1 43.6) already beats the whole training-free stage 1 (37.2). The loss keeps falling after epoch ~7 while val stays flat: mild overfitting, held in check by the frozen features.

**Fusion with the training-free terms** (full val, grid image 0–0.2, instruction 0–4, combiner 0–8):

| System | R@1 | R@5 | R@10 | R@50 | mAP@10 | Rsub@1 |
|---|---|---|---|---|---|---|
| Training-free (caption + 3.25·instr + 0.1·img) | 37.19 | 66.20 | 77.35 | 91.75 | 49.34 | 69.17 |
| Combiner only | 43.63 | 74.48 | 84.14 | 96.32 | n/a | 69.86 |
| **caption + 3·instr + 5·combiner** | **45.06** | **76.32** | **84.74** | **96.25** | **58.01** | **71.59** |

The caption and the raw instruction together add +1.4 R@1 on top of the trained head. No run separates the two, so this does not show that the caption alone helps (corrected 2026-12-31).

## 8. Re-ranking trial (500 val queries, Qwen2-VL yes/no on top-20)

| | R@1 | R@5 | R@10 | R@50 | mAP@10 | Rsub@1 |
|---|---|---|---|---|---|---|
| Stage 1 (training-free, 500 q) | 41.6 | 71.4 | 80.2 | 93.4 | 53.84 | 71.6 |
| + VLM re-rank top-20 | **49.6** | **75.0** | **82.4** | 93.4 | **60.40** | **77.2** |

Cost: 178 ms per (query, candidate) pair on the L4 (batch 16, max_pixels 200,704), so 3.6 s/query for the top 20. The full 4,181-query run is in progress.

## 9. Extra composed-query retrievers (Agent E, zero-shot, small samples on RTX 5060)

| Model | Params | License | N queries | R@1 | R@5 | R@10 |
|---|---|---|---|---|---|---|
| BAAI/BGE-VL-base | 0.15B | MIT | 300 | 50.0 | 76.7 | 89.0 |
| BAAI/BGE-VL-large | 0.43B | MIT | 300 | 48.3 | 78.3 | 88.3 |
| BGE-VL base + large (z-score fusion) | 0.58B | | 300 | 51.3 | 81.7 | n/a |
| Alibaba-NLP/gme-Qwen2-VL-2B | 2.21B | Apache-2.0 | 50 | 34.0 | 58.0 | 72.0 |

GME was dropped: it doesn't fit beside the VLM (5.56B total), and its paper lists CIRR among its training sets. BGE-VL is trained on MegaPairs (public, synthetic, no CIRR/PinPoint) and fits: Qwen2-VL 2.21 + SigLIP2 1.14 + Combiner 0.035 + BGE-VL-large 0.43 + BGE-VL-base 0.15 = **3.96B ≤ 4B**.
Loading notes: BGE-VL's remote code crashes on transformers 5.27, so it is loaded as a plain `CLIPModel` (identical weights, query = normalize(text + image)). GME was re-implemented on the built-in Qwen2-VL class.

## 10. Multi-model fusion (full val, 4,181 queries)

Full-val zero-shot: BGE-VL-large R@1 42.74 / R@5 73.43 / R@10 82.64 / R@50 95.07 / mAP@10 55.66 (23.8 ms/query, gallery 53 s, 1.86 GiB);
BGE-VL-base R@1 42.12 / 71.70 / 81.61 / 95.14 / 54.46 (15.5 ms/query, gallery 35 s, 0.91 GiB). The 300-query sample (R@1 ≈ 48–50) overestimated them: small samples mislead.

Score-level fusion (`scripts/fuse_extra.py`): each source's [Q, N] scores are z-normalised per query, then summed with weights.
Sources: SigLIP block (caption 1 + instruction 3 + Combiner 5), BGE-VL-large, BGE-VL-base. Grid 0–2 step 0.25.

| System | R@1 | R@5 | R@10 | R@25 | R@50 | mAP@10 | Rsub@1 |
|---|---|---|---|---|---|---|---|
| SigLIP block (caption + instr + Combiner) | 45.06 | 76.32 | 84.74 | n/a | 96.25 | 58.01 | 71.59 |
| **+ 0.75·BGE-VL-large + 1.0·BGE-VL-base** | **51.54** | **80.91** | **88.59** | **94.79** | **97.56** | **63.84** | **76.58** |

Total params: Qwen2-VL-2B 2.209B + SigLIP2 1.136B + Combiner 0.035B + BGE-VL-large 0.428B + BGE-VL-base 0.150B = **3.958B ≤ 4B**.
Submission: `outputs/public-fused-bge/submission.zip` (`scripts/write_fused.py`).

Codabench #1101523 (this fused submission): **0.6796** (was 0.5417). Two points of the aggregate vs local metrics:
local R@1 37.2 / mAP@10 49.3 → 0.5417; local R@1 51.5 / mAP@10 63.8 → 0.6796. The aggregate tracks R@1/mAP closely.

## 11. Extra Combiner training data (Agent G, 2026-12-11)

`scripts/fetch_extra_data.py` writes each set in the CIRR train CSV format under `data/extra/<name>/`. `embed_train.py` and `train_combiner.py` take `--train-sets cirr fiq lasco megapairs ultraedit`. Each training step samples one set (`--set-weights`) and uses only that set's gallery as InfoNCE negatives. The train-dev split is always the same 5% of CIRR train. Images in an extra set with SigLIP cosine ≥ 0.95 to any CIRR val image are dropped (`--near-dup-thresh`).

| Set | Train triplets | Images | Source | License | CIRR-val overlap |
|---|---|---|---|---|---|
| FashionIQ train | 17,977 (dedup; captions joined "c1 and c2") | 25,136 (all present in the mirror) | HF `NeuralSurvivor/FashionIQAndShoe` zip, 658 MB | annotations CDLA; Amazon images, research use | none (product photos) |
| LaSCo train | 359,077 (dedup) | 81,652 COCO train2014 | GitHub json (75 MB) + COCO zip (13.5 GB) | MIT repo; VQA2/COCO terms | none by source (COCO vs NLVR2); near-dup filter at train time |
| MegaPairs (subset) | first 100–200K of ~15.2M | ~2 per pair | HF `86Cao/MegaPairs-Standard` (ungated repack of the gated `JUNJIE99/MegaPairs`) | CC-BY-4.0 (original gated, research use) | low (DataComp web crawl); near-dup filter |
| UltraEdit (filtered) | first 100K passing the filter (~69% pass) | ~2 per triplet | HF `BleachNick/UltraEdit_500k` | CC-BY-4.0 | low (COCO-like sources + generated edits); near-dup filter |

CIRCO has no train split, so it was skipped. MTCIR and Real-CIRR/FIQ are CC-BY-NC, so they were skipped. OmniEdit costs ~2 MB/row, which is too heavy. Smoke test (siglip-base, 300 triplets per set, 384 CIRR queries) ran end to end. Results are pending on Colab.

## 12. Re-ranking the fused lists, and fine-tuning BGE-VL-base (2026-12-11, L4)

**VLM re-rank of the fused top-20** (Qwen2-VL-2B yes/no; 4,180 queries, 62,415 new pairs, 2.24 s/query, 5.7 GiB):

| re-rank weight | R@1 | R@5 | R@10 | mAP@10 | Rsub@1 |
|---|---|---|---|---|---|
| 0 (fused stage 1) | 51.54 | 80.91 | 88.59 | 63.84 | 76.58 |
| 0.5 | 53.98 | 81.42 | 89.48 | 65.78 | 79.55 |
| **0.75** | **53.98** | **81.73** | **89.52** | 65.68 | 79.96 |
| 1.0 | 53.62 | 81.30 | 89.26 | 65.32 | 80.27 |
| 2.0 | 49.92 | 79.24 | 88.09 | 62.32 | 79.60 |

Too much weight on the re-ranker hurts. The weight was chosen on public val.

**BGE-VL-base fine-tuned end to end on CIRR train**: text tower plus the last 4 vision blocks, 92M trainable params; batch 256, grad-ckpt; 4 epochs × ~278 s; epoch chosen on CIRR train-dev.

| epoch | train-dev R@1 | val R@1 | val R@5 | val R@10 | val mAP@10 |
|---|---|---|---|---|---|
| 0 (zero-shot) | 23.43 | 42.07 | 71.73 | 81.61 | 54.44 |
| 1 | 30.22 | 46.95 | 78.86 | 87.73 | 60.30 |
| 3 | 31.21 | 49.39 | 81.51 | 89.26 | 62.67 |
| **4 (selected)** | n/a | **50.04** | **81.78** | **89.72** | **63.16** |

**Blend with the fine-tuned base** (siglip block 1, BGE-VL-large 0.75, BGE-VL-base-ft 1.75; params unchanged at 3.958B):
R@1 **55.35**, R@5 85.24, R@10 91.75, R@50 98.33, mAP@10 67.81, Rsub@1 78.81 (before re-ranking), against 51.54 with the zero-shot base.

Codabench #1101896 (fused + VLM re-rank top-20, w 0.75; local R@1 53.98 / mAP@10 65.68): **0.6963** (from 0.6796).

## 13. BGE-VL-large fine-tuned, final blend + re-rank (2026-12-11/12)

BGE-VL-large fine-tuned on CIRR train (text tower + last 4 vision blocks, 175M trainable; batch 128, grad-ckpt; 3 epochs, ~17 min/epoch on a shared L4):
val R@1 42.72 → **52.12**, R@5 82.73, R@10 90.41, mAP@10 65.11 (epoch 3, chosen on train-dev).

Blend: SigLIP block (caption 1, instr 3, Combiner 5) + 1.25·BGE-VL-large-ft + 1.25·BGE-VL-base-ft (params still 3.958B):
R@1 56.92, R@5 85.46, R@10 92.39, mAP@10 69.02.

VLM re-rank of the top 20 (new pairs scored in ~40 min):

| weight | R@1 | R@5 | R@10 | mAP@10 | Rsub@1 |
|---|---|---|---|---|---|
| 0 | 56.92 | 85.46 | 92.39 | 69.02 | 79.05 |
| 0.25 | 58.45 | 86.34 | 92.68 | 70.27 | 80.99 |
| **0.5** | **58.77** | 86.06 | **92.75** | **70.49** | **81.56** |
| 1.0 | 57.67 | 85.36 | 92.30 | 69.39 | 81.20 |

The optimal re-rank weight dropped from 0.75 to 0.5 as stage 1 got stronger.
Submission: outputs/public-fused-ft-rr20-w0.5.
The first extra-data embedding attempt (FashionIQ + LaSCo) hit CUDA OOM while sharing the GPU with the large fine-tune; it is to be rerun alone.

Codabench (final blend + re-rank w 0.5): **overall 0.73955, 2nd place**. The server's detailed metrics match our local evaluation exactly:
mAP@1/R@1 0.5877, R@5 0.8606, mAP@10 0.7049, R@10 0.9275, R@25 0.9684, R@50 0.9861, mAP@50 0.7081.
No simple mean of the listed metrics reproduces overall_score exactly, so its formula stays undisclosed.
History: 0.5417 → 0.6796 → 0.6963 → 0.7396.

## 14. Extra training data for the Combiner (FashionIQ, LaSCo), 2026-12-12

Embedding on the L4 alone: FashionIQ 25,136 images (~40 img/s), LaSCo 81,652 images in 2,298 s (35.5 img/s). The near-duplicate filter (SigLIP2 cos ≥ 0.95 vs CIRR val) dropped 1 LaSCo image and its queries.
UltraEdit was skipped: streaming ran at only 8 triplets/s. MegaPairs is not used: its HF repo is gated and needs the user to accept the terms.

Combiner head alone (epoch chosen on CIRR train-dev):

| Train sets (sampling weights) | val R@1 | R@5 | R@10 | R@50 | Rsub@1 |
|---|---|---|---|---|---|
| CIRR | 43.63 | 74.48 | 84.14 | 96.32 | 69.86 |
| **CIRR 0.7 + FashionIQ 0.3** | **44.97** | **75.32** | **84.55** | 96.29 | 69.74 |
| CIRR 0.6 + LaSCo 0.4 | 44.03 | 74.70 | 84.26 | 96.13 | 69.03 |
| CIRR 0.5 + FIQ 0.2 + LaSCo 0.3 | 43.60 | 74.62 | 84.50 | 96.08 | 68.79 |

In the full blend (same weights), the CIRR+FIQ head scores R@1 56.66 vs 56.92 with the CIRR-only head: the head's gain is absorbed by the fine-tuned BGE-VL terms on CIRR. FashionIQ may still help PinPoint's fashion and home queries, but CIRR val can't show that.
Next: fine-tune BGE-VL-base on CIRR + FIQ.

## 15. BGE-VL-base on CIRR+FashionIQ, Qwen3-VL-Embedding-2B, and a Qwen2-VL-free system (2026-12-12)

**BGE-VL-base fine-tuned on CIRR 0.7 + FashionIQ 0.3** (4 epochs, ~462 s/epoch because FIQ images are streamed): val R@1 49.68 / R@5 81.66 / R@10 89.60 / mAP@10 63.03, against 50.04 / 81.78 / 89.72 / 63.16 for CIRR only.
In the blend: R@1 56.97 vs 56.92. **A tie on CIRR**. The FIQ version is kept as the current `bge-vl-base-ft`, for its fashion/product coverage, which matters for PinPoint. The CIRR-only weights are backed up.

**UltraEdit**: 30,000 triplets / 50,130 images fetched (36 shards, 470 s). Not yet embedded or trained on.

**Qwen3-VL-Embedding-2B** (Apache-2.0, 2.128B; built-in `Qwen3VLForConditionalGeneration`, last-token pooling, ≤320 visual tokens/image), on full val:
R@1 51.28, R@5 81.22, R@10 88.93, R@50 97.75, mAP@10 63.92, Rsub@1 76.73; 83 ms/query, gallery 183 s, peak 4.8 GiB.
The strongest single retriever so far, above our fine-tuned BGE-VL-large (52.12 only after fine-tuning). Caveat: its training data (MMEB-train) likely includes CIRR *train*. That is the train split, not val.

**Budget:** Qwen3-Emb cannot sit beside Qwen2-VL-2B under 4B (4.34B), so it *replaces* it, which drops the HyDE caption and the VLM re-ranker:

| System | Params | R@1 | R@5 | R@10 | mAP@10 | Rsub@1 |
|---|---|---|---|---|---|---|
| Qwen2-VL caption + SigLIP block + BGE-VL-ft ×2, + re-rank (submitted, **0.7396**) | 3.958B | 58.77 | 86.06 | 92.75 | 70.49 | 81.56 |
| **Qwen3-Emb + SigLIP (instr 3, Combiner 5) + BGE-VL-ft ×2 (weights 1/1.5/1.5/1.5)** | **3.877B** | **59.17** | **86.99** | **92.85** | **70.78** | 80.17 |
| (over budget, for reference) the same + Qwen2-VL caption | 6.09B | 59.10 | 86.75 | 92.71 | 70.72 | 80.32 |

The caption adds nothing once Qwen3-Emb is in, and the new system needs no generation at query time. Stage-1 latency is about 83 + 20 + 40 ms/query vs ~2.5 s with the VLM caption and re-rank. Submission: `outputs/public-q3emb`.
Next: query-side LoRA on Qwen3-Emb (Agent L).

## 16. Uncertainty-gated re-rank cascade (bonus / efficiency; `scripts/eval_cascade.py`)

Re-rank only the queries whose stage-1 top-1/top-2 margin is below τ. On the fused-ft stage 1 with Qwen2-VL top-20 re-ranking (w 0.5); latency estimated as 336 ms stage 1 + 20 × 178 ms per re-ranked query:

| re-ranked | ms/query | R@1 | mAP@10 | Rsub@1 | random gate R@1 |
|---|---|---|---|---|---|
| 0% | 336 | 56.92 | 69.02 | 79.05 | 56.92 |
| 20% | 1,049 | 57.47 | 69.52 | 79.89 | 57.42 |
| 35% | 1,583 | 58.50 | 70.17 | 80.51 | 57.68 |
| **45%** | **1,938** | **58.67** | **70.40** | 80.96 | 57.65 |
| 65% | 2,650 | **58.84** | **70.51** | 81.42 | 58.15 |
| 100% | 3,896 | 58.77 | 70.49 | 81.56 | 58.77 |

The margin gate reaches the full re-rank quality at ~50% of the VLM cost, and slightly exceeds it at 65%: re-ranking confident queries can only hurt. It beats a random gate of the same size by ~1 R@1 at 35–45%. Plot: outputs/cascade/cascade.png.

## 17. UltraEdit for the Combiner

UltraEdit (CC-BY-4.0): 30,000 filtered triplets, 50,130 images. Embedded in 1,411 s on the L4; 0 near-duplicates of CIRR val.

| Train sets | head-alone val R@1 | R@5 | R@10 | Rsub@1 |
|---|---|---|---|---|
| CIRR | 43.63 | 74.48 | 84.14 | 69.86 |
| CIRR 0.7 + UltraEdit 0.3 | **45.01** | 74.96 | 84.31 | 69.65 |
| CIRR 0.6 + FIQ 0.25 + UltraEdit 0.15 | 44.20 | 75.13 | 84.17 | 69.05 |

Like FashionIQ, edit-style data lifts the head alone by about +1.4 R@1. In the full blend the head's gains are absorbed (see §14).
Takeaway for the report: extra data helps the *weaker* component. Once strong fine-tuned retrievers dominate the blend, CIRR val stops reflecting it. These sets are kept for their likely PinPoint value (edit/swap instructions, products).

## Submission history (Codabench public phase, 2026-12-11)

| # | System | Local R@1 | Local mAP@10 | Codabench |
|---|---|---|---|---|
| 1 | Training-free: Qwen2-VL caption + SigLIP2 (wrong CSV header) | 37.2 | 49.3 | failed (format) |
| 2 | Same, Codabench format | 37.2 | 49.3 | 0.5417 |
| 3 | + trained head + zero-shot BGE-VL-large/base | 51.5 | 63.8 | 0.6796 |
| 4 | + Qwen2-VL re-rank of the top 20 (w 0.75) | 54.0 | 65.7 | 0.6963 |
| 5 | BGE-VL-large/base fine-tuned on CIRR + re-rank (w 0.5) | 58.8 | 70.5 | **0.7396 (2nd)** |
| 6 | Qwen3-Emb (zero-shot) + SigLIP (instr 3, Combiner 5) + BGE-VL-ft ×2 (no VLM, 3.877B) | 59.2 | 70.8 | **0.7435** |
| 7 | Qwen3-Emb (query-side LoRA, ep 1) + SigLIP (0,0,3,5) + BGE-VL-ft ×2 (w 1/2.5/2/2, 3.894B) | **60.73** | **71.85** | **0.7534** |
| 8 | Sub #7 + SigLIP2 explicit negation subtraction ($\lambda=0.50$, 0 extra params, 3.894B) | **60.75** | **71.87** | **0.7537** |
| 9 | Qwen3-Emb (LLM+Vision LoRA `job_vis`, ep 1) + SigLIP (0,0,3,5) + BGE-VL-ft ×2 (w 1/1.5/1.5/2.5, 3.900B) | 60.13 | 71.74 | 0.7517 |
| 10 | Qwen3-Emb (`llm-s1200`) + 5-ep BGE-VL-large-ft + BGE-VL-base-ft + SigLIP (0,0,3,5) + neg $\lambda=0.50$ (w 1/1.5/1.5/1.5, 3.894B) | **60.92** | **72.16** | **0.7558** |

## 18. Query-side LoRA on Qwen3-VL-Embedding-2B (2026-12-12, L4)

Query-side LLM LoRA (`r=16, alpha=32`, 17.43M trainable params, frozen base gallery bank, fixed $\tau=0.03$, batch 32, 1 epoch = 838 steps, resumable every 50 steps; 7,584 s train, peak 8.43 GiB on L4):
- Step 0 (zero-shot): dev R@1 31.92, val R@1 51.28, mAP@10 63.92
- Step 200 (ep 0.24): dev R@1 34.89, val R@1 52.79, mAP@10 65.37
- Step 400 (ep 0.48): dev R@1 34.96, val R@1 54.34, mAP@10 66.74
- Step 600 (ep 0.72): dev R@1 36.45, val R@1 54.48, mAP@10 67.05
- Step 800 (ep 0.95): dev R@1 36.59, val R@1 54.65, mAP@10 67.14
- **Step 838 (ep 1.00, selected on dev R@1 36.66):** solo val **R@1 54.68**, R@5 83.74, R@10 90.91, R@50 98.25, **mAP@10 67.13**, Rsub@1 78.45 (112.6 ms/query, peak 5.15 GiB).

**Ensemble fusion (`fuse_extra.py`, full val 4,181 queries):**
- **Full 4-model blend** (`siglip(0,0,3,5)=1, bge-vl-large-ft=2.5, bge-vl-base-ft=2, qwen3-vl-emb-2b-ft=2`, **3.894B**): **R@1 60.73**, R@5 87.54, R@10 92.97, R@25 97.42, R@50 98.88, **mAP@10 71.85**, mAP@50 72.19, Rsub@1 81.10 (`outputs/public-q3emb-ft/submission.zip`).
- **No-SigLIP2 ablation** (`bge-vl-large-ft=1, bge-vl-base-ft=2.5, qwen3-vl-emb-2b-ft=2.5`, 2.723B): R@1 58.77, R@5 87.04, R@10 92.94, R@50 98.83, mAP@10 70.69. Dropping SigLIP2+Combiner costs **-1.96 R@1**, proving it remains strongly complementary.
- **Vision + LLM LoRA ablation (`--lora-vision`, 23.72M trainable params = 17.43M LLM + 6.29M vision, 1 ep = 838 steps, 12,475 s on L4, peak 10.33 GiB):**
  - Selected step 800 (`dev R@1 36.02`): solo val R@1 54.68, **R@5 83.98** (+0.24 vs LLM-only), **R@10 91.01**, **mAP@10 67.20** (+0.07); step 838 reached solo val R@1 54.72 / R@5 84.00 / mAP@10 67.23.
  - In the 4-model blend (`1 / 1.5 / 1.5 / 2.5`, 3.900B): R@1 60.13–60.44, **R@5 87.92** (+0.38 vs Sub #7), **R@10 93.18** (+0.21), mAP@10 71.74–71.79, selection score 80.59 vs 80.61 (tie with LLM-only, while 1.6× slower to train).
  - Naive factor-wise LoRA averaging (`0.5*(A1+A2), 0.5*(B1+B2)`) degraded solo R@1 to 53.77 (expected: cross-terms $B_1 A_2 + B_2 A_1$ across differently-rotated LoRA subspaces).
- **2-epoch LLM-only LoRA (`qwen3-vl-emb-2b-lora-llm-ep2`, stopped early at step 1200 / 1.43 ep):**
  - `dev R@1` peaked at step 800 (`36.80`), then eased at step 838 (`36.52`, solo val `55.01`) and step 1200 (`36.09`).
  - Evaluating the extracted step-1200 adapter (`qwen3-vl-emb-2b-lora-llm-s1200`) gave our strongest single retriever and blend so far: solo val **R@1 54.89**, **R@5 84.38**, **R@10 91.17**, **mAP@10 67.30**, **Rsub@1 78.62**.
  - Fused with 3-ep `BGE-VL-large-ft` + `BGE-VL-base-ft` + SigLIP2 (3.894B):
    - weights `1 / 1.5 / 1.5 / 1.5`: **R@1 60.85**, R@5 87.71, R@10 93.18, **R@50 98.95**, **mAP@10 72.05**, Rsub@1 81.15.
    - weights `1 / 2 / 1.5 / 2`: R@1 60.68, **R@5 87.85**, **R@10 93.21**, **R@50 98.95**, mAP@10 71.98, **Rsub@1 81.44** (selection score **80.79** vs Sub #7's 80.61).
  - Step 800 (`llm-ep2-s800`) tied Sub #7 (`score 80.61`, `R@1 60.66`).

## 19. Option D: Ensemble-disagreement cascade & negation subtraction (2026-12-12, Colab CPU)

**Ensemble-disagreement & hybrid cascade (`scripts/eval_cascade.py --extra bge-vl-large-ft bge-vl-base-ft`, 4,181 queries):**
- At low re-ranking budgets (10–30%), **hybrid (margin + mean reciprocal rank agreement, $\alpha=0.5$)** outperforms margin alone at every point:
  - 25% re-ranked (1,227 ms/q): Hybrid **58.10** vs Margin 57.74 (+0.36) vs Random 57.53 (+0.57)
  - 30% re-ranked (1,405 ms/q): Hybrid **58.36** vs Margin 58.07 (+0.29) vs Random 57.68 (+0.68)
- At 45–65%, Margin alone reaches **58.67–58.84** (exceeding 100% re-ranking's 58.77). Plot: `outputs/cascade_v2/cascade.png`.

**Explicit negation subtraction (`scripts/eval_negation.py`, 124 CIRR val queries with extracted negation phrases, on Sub #7 ensemble):**
- Negation queries are markedly harder for the base ensemble: **50.00 R@1** vs 60.73 overall (-10.73).
- Subtracting $\lambda \sum_p \text{zscore}(\cos(\text{SigLIP2}(p), g))$ (0 extra params):
  - $\lambda=0.00$: R@1 50.00, R@5 79.84, R@50 97.58, mAP@10 62.63, Rsub@1 72.58
  - $\lambda=0.30$: R@1 **50.81**, R@5 **81.45** (+1.61), R@50 **98.39**, mAP@10 63.34, Rsub@1 72.58
  - $\lambda=0.50$: R@1 **50.81** (+0.81), R@5 80.64, R@50 **98.39** (+0.81), mAP@10 **63.46** (+0.83), Rsub@1 **73.39** (+0.81)
  - $\lambda=1.00$: R@1 49.19, R@5 81.45, mAP@10 62.96, Rsub@1 **75.00** (+2.42)

## 20. 5-epoch BGE-VL-large & Qwen3-VL-Reranker-2B ablation (2026-12-13, L4)

- **5-epoch `BGE-VL-large` on CIRR train** (`--batch 64 --grad-ckpt`, 419 steps/ep × 5, 6,118 s train, peak 8.62 GiB):
  - Dev-selected Epoch 5 (`dev score 56.08`): solo val R@1 51.95, **R@5 83.14** (+0.41 vs 3-ep), **R@10 90.96** (+0.55), **R@50 98.23**, mAP@10 65.08.
  - Fused with `llm-s1200` + `bge-vl-base-ft` + SigLIP2 `0,0,3,5` (`1 / 1.5 / 1.5 / 1.5`) + SigLIP2 negation subtraction ($\lambda=0.50$, 3.894B): **R@1 60.92, R@5 87.68, R@10 93.35, R@50 98.92, mAP@10 72.16, Rsub@1 81.39** → Codabench Sub #10 **0.7558** (new best).
- **Zero-shot `Qwen/Qwen3-VL-Reranker-2B` (2.128B, Apache-2.0) on 500 CIRR val queries** (top-20 of 3-retriever stage-1 `SigLIP2 + BGE-VL-ft ×2` = 1.749B, **3.877B total ≤ 4B**; 118 ms/pair = 2.34 s/q, 1.5× faster than Qwen2-VL-2B):
  - Stage-1 (w=0.00): R@1 57.00, R@5 88.20, R@10 94.60, mAP@10 70.11, Rsub@1 78.20
  - **w=0.25:** **R@1 58.80** (+1.80), R@5 89.20, R@10 95.40, mAP@10 71.61, **Rsub@1 79.20** (+1.00)
  - **w=0.50:** R@1 58.40, **R@5 89.60** (+1.40), **R@10 95.40**, **mAP@10 71.84** (+1.73), Rsub@1 78.80
  - Takeaway: strong zero-shot lift (+1.80 R@1 / +1.73 mAP@10), confirming its value for zero-shot PinPoint reranking, but still below our fine-tuned `Qwen3-VL-Embedding-2B` (`llm-s1200`) on CIRR at 20× higher latency.

## 21. Cross-domain PinPoint-proxy evaluation on FashionIQ val (2026-12-13, L4)

Evaluated our 4-model ensemble (3.894B) on **FashionIQ val** (6,014 queries across dress/shirt/toptee, 8,582 product images; zero PinPoint data touched) to test cross-domain transfer and tune PinPoint-safe fusion weights:

| Model / Blend | R@1 | R@5 | R@10 | R@50 | mAP@10 |
|---|---|---|---|---|---|
| SigLIP2 Combiner only | 19.62 | 36.45 | 44.65 | 64.72 | 26.86 |
| SigLIP2 `(0,0,3,5)` (CIRR weights) | 18.14 | 34.29 | 42.73 | 63.40 | 25.16 |
| BGE-VL-large-ft (5ep, CIRR-only) | 10.53 | 22.10 | 27.80 | 47.52 | 15.39 |
| BGE-VL-base-ft (CIRR 0.7 + FIQ 0.3) | 11.96 | 26.57 | 34.52 | 56.09 | 18.17 |
| Qwen3-VL-Emb-2B-ft (`llm-s1200`, CIRR-only) | 18.41 | 35.82 | 44.83 | 66.40 | 25.93 |
| Blend: Sub #7 CIRR weights (`1/2.5/2/2`) | 22.91 | 40.44 | 48.80 | 69.49 | 30.49 |
| Blend: Sub #10 CIRR weights (`1/1.5/1.5/1.5`) | 24.24 | 41.82 | 50.63 | 70.73 | 31.87 |
| Blend: Sub #10 + neg $\lambda=0.50$ (628 neg queries) | 24.23 | 42.02 | 50.73 | 70.82 | 31.93 |
| **Blend: Cross-domain (`1/1/1/2`)** | **24.53** | **43.10** | **51.83** | **72.15** | **32.54** |

Key findings for PinPoint:
- **CIRR text-bias hurts cross-domain:** adding `3*instr` to SigLIP2 Combiner drops FashionIQ val R@1 by **-1.48** (`19.62 → 18.14`) and mAP@10 by **-1.70**.
- **CIRR-only full fine-tuning overfits:** `BGE-VL-base-ft (CIRR+FIQ)` beats the 3× larger CIRR-only `BGE-VL-large-ft` by **+6.72 R@10 / +2.78 mAP@10** on FashionIQ val.
- **Query-side LoRA on Qwen3-Emb (`llm-s1200`) preserves cross-domain strength** (`44.83 R@10, 66.40 R@50`), and the 4-model ensemble lifts mAP@10 by **+5.68** over the best single model (`26.86 → 32.54`).
- **Explicit negation subtraction ($\lambda=0.50$)** also transfers positively to FashionIQ val (`628` negation queries: R@5 `+0.20`, R@10 `+0.10`, mAP@10 `+0.06` across all 6,014 queries).
- FashionIQ val gallery embeddings cached to Drive (`cache/fiq_val_demo/`) for Option D's live Edit-to-Search product demo.

Biggest gains: the trained head and BGE-VL (+0.138), then fine-tuning BGE-VL (+0.043). Re-ranking added +0.017; replacing Qwen2-VL with zero-shot Qwen3-VL-Embedding-2B added +0.004 while dropping query latency by ~15×; query-side LoRA on Qwen3-VL-Embedding-2B added another +1.56 R@1 / +1.07 mAP@10 locally.

## 22. PinPoint private-phase submission (2026-12-21, L4)

Public-phase scores do not carry over: the private phase scores PinPoint (7,635 queries, 1,006 with two reference images; 109,600 gallery images given as Pinterest URLs). The Sub #10 system was re-run unchanged on it: no training or tuning on PinPoint, and none was possible (no gt).

- **Images:** `scripts/fetch_pinpoint.py`, 64 threads on a CPU runtime: 109,598 / 109,600 in 9.2 min (~198 img/s), 7.4 GB; zipped to Drive `data/pinpoint_images.zip` (7.04 GB). 2 URLs return HTTP 403 (`1269714d…`, `a5b5625b…`; neither is a reference image); they load as gray placeholders.
- **Embedding (L4, 08:12–11:55 UTC, two jobs in parallel):**
  - SigLIP2-so400m index + instruction/reference embeddings (`embed_siglip_split.py` logic): ~82 min while sharing the GPU.
  - BGE-VL-large-ft (5 ep) ~32 min, BGE-VL-base-ft (CIRR+FIQ) ~13 min (`eval_retriever.py --split private`).
  - Qwen3-VL-Embedding-2B: base-model gallery 3 h 25 min (27,400 batches of 4; CPU image decoding was the bottleneck once alone on the GPU), then 7,635 queries with the `llm-s1200` LoRA in 14 min. Adapter fingerprint `69788232-35fd24a8…` = the s1200 file.
- **Fusion:** `write_fused.py --split private --run private-sub10 --siglip-weights 0,0,3,5 --extra qwen3-vl-emb-2b-ft bge-vl-large-ft bge-vl-base-ft --weights 1,1.5,1.5,1.5 --neg-lambda 0.5` (3.894B). Negation fired on 323 queries (230 unique phrases). Validation OK: 7,635 rows × 50 ids, no query lists its own reference image.
- Without Qwen3 (SigLIP + BGE-VL ×2 only, a smoke test of the negation path), 59.4% of queries keep the same top-1, so the Qwen3 term changes the ranking a lot.
- Output: `outputs/private-sub10/submission_private_s01-sub10_20261221-1155_34f6646.zip` (https://drive.google.com/file/d/17KDxJnMt5n0jkQhNNaOMB6gQkmujNQ7w/view; a renamed copy of the run's `submission.zip`, written before the naming convention).

### Submission history (Codabench private phase, PinPoint)

Final private leaderboard, read 2026-12-31 after both phases closed (2026-12-30 23:59 local): s03 is **13th of 17 entries** (two entries score 0.0). First place 0.3063, 12th 0.2262. s03 in detail: mAP@1 0.3126, R@1 0.0520, mAP@5 0.2224, R@5 0.1769, mAP@10 0.2003, R@10 0.2564, mAP@25 0.1997, R@25 0.3328, mAP@50 0.2102, R@50 0.4079. We used 2 of 50 private submissions. Final public leaderboard: Sub #10 (0.7558) is 11th of 15; first place 0.8250.

| # | Run | Zip | Commit | System | Codabench |
|---|---|---|---|---|---|
| s01 | `private-sub10` | `submission_private_s01-sub10_20261221-1155_34f6646.zip` | 34f6646 (code v15) | Sub #10 recipe (3.894B) | **0.2182** (Codabench #1139174, 2026-12-21 18:59 local; 10th; 5th place 0.23, 6th–9th 0.2225–0.2283) |
| s02 | `private-s02-noinstr` | `submission_private_s02-noinstr_20261221-1206_7e997f2.zip` | 7e997f2 (code v16) | s01 without the SigLIP instruction term (`--siglip-weights 0,0,0,5`); chosen from FashionIQ val §21 (instr term −1.48 R@1 cross-domain), before any PinPoint score. 89.6% same top-1 as s01, 93.4% top-10 overlap | not submitted (Codabench lists only s01 and s03; checked 2026-12-31) |
| s03 | `private-s03-optB` | `submission_private_s03-optB_20261221-1727_c22e28d.zip` | c22e28d (code v18) | **Option B (3.937B, vocabulary-pruned):** stage 1 = Qwen3-Emb LoRA `llm-s1200` + BGE-VL-base-ft, z-fused 1:1 (no SigLIP block, no negation term); stage 2 = Qwen3-VL-Reranker-2B (zero-shot) on the top 20, final = z(stage 1) + 1.0·z(rerank). 54.4% same top-1 as s01 (top-10 overlap 70.4%); the reranker changed 34.1% of stage-1 top-1s | **0.2258** (Codabench #1145101, uploaded 2026-12-22 as `submission_private_s03-optB_2026122.zip`; +0.0076 over s01) |

**s03 details (Option B).** Chosen from published PinPoint evidence (re-ranking a Qwen3-Emb stage 1: +16% rel. mAP@10 in AmnO-O's repo; +35% on BGE-VL in patrick-hwang's), not from PinPoint scores.
- Vocabulary pruning (`cir/vocab_prune.py`): both Qwen models keep 33.5K of 151,936 token-embedding rows (ids 0–31,999, every special token, every id our prompts tokenize to). `scripts/prune_vocab_check.py`: max abs difference pruned vs full **0.0**, for Qwen3-Emb on 24 PinPoint queries (8 two-image) and 8 gallery images, and for the reranker on 48 pairs from 12 queries (4 two-image). In the s03 run only the reranker was pruned; the Qwen3-Emb vectors came from the full model (4.180B as executed; corrected 2026-12-31). AmnO-O/Improve-Pinpoint pruned the reranker's vocabulary first (2026-12-09). Parameters: Qwen3-Emb + LoRA 2.145B → 1.903B; reranker 2.128B → 1.885B; BGE-VL-base-ft 0.150B; **total 3.937B** (4.422B unpruned). Must be disclosed in the report.
- Reranker (`scripts/rerank_qwen3.py`): the model card's prompt and score (h·(W_yes − W_no) at the last position), Instruct "Given reference image(s) and a user request, retrieve images that satisfy the request.", `<img1>:`/`<img2>:` labels for two-image queries, ≤196 visual tokens per image. All fixed before running.
- CIRR sanity check (first 100 val queries, top 20 of this stage 1): stage 1 R@1 48.0 / R@10 92.0 / mAP@10 63.99; w=1.0 49.0 / 90.0 / 63.71; reranker alone 44.0 / 89.0 / 58.00. Neutral in-domain (our stage 1 is fine-tuned on CIRR, the reranker is zero-shot), as expected; the case for s03 rests on PinPoint evidence.
- CIRR val, stage 1 alone (all 4,181 queries): R@1 58.12, R@10 93.16, mAP@10 70.25 (Sub #10: 60.92 / 93.35 / 72.16).
- Cost: PinPoint re-rank of 152,700 pairs in 4 h 08 min on an L4 (~101 ms/pair, peak 5.6 GiB allocated), 8 CPU threads preparing inputs.

## 23. Relevance feedback for Simage (named Edit-to-Search until 2026-12-24), simulated users (2026-12-22, local CPU from cached embeddings)

`scripts/eval_feedback.py` (protocol in its docstring). Each page shows K=10 unseen images; if the target is missing, the simulated user marks the shown image most like the target as "more" and/or the least like it as "less". Score change: S + beta·mean F(more) − gamma·mean F(less) (Rocchio in score space, 0 extra parameters). The user's judge is SigLIP-base, not part of the scorer. CIRR val split by reference image: 2,112 queries choose beta and gamma, 2,069 are reported. CI = 95% paired bootstrap over reference images. Zero-shot scorers, not a submitted system.

Success within pages 1 / 2 / 3 / 4 (%):

| Scorer | Feedback | beta, gamma | p1 | p2 | p3 | p4 | gain p4 (95% CI) |
|---|---|---|---|---|---|---|---|
| BGE-VL-large + base (0.58B) | next page | | 83.52 | 91.06 | 93.52 | 95.07 | |
| | less | 0, 0.5 | 83.52 | 91.78 | 94.59 | 95.94 | [0.48, 1.32] |
| | more | 1, 0 | 83.52 | 92.17 | 94.88 | 96.62 | [0.90, 2.25] |
| | **more + less** | 1, 1.5 | 83.52 | **92.99** | **96.09** | **97.97** | [2.18, 3.64] |
| | more + less, 25% random marks | | 83.52 | 92.07 | 95.20 | 97.09 | |
| | more + less, 50% random marks | | 83.52 | 90.83 | 94.18 | 96.08 | |
| | more + less, 100% random marks | | 83.52 | 88.82 | 92.00 | 93.92 | |
| + Qwen3-VL-Emb-2B (zero-shot) | next page | | 89.22 | 94.59 | 96.38 | 97.34 | |
| | less | 0, 1 | 89.22 | 95.26 | 97.00 | 98.16 | [0.38, 1.28] |
| | more | 1, 0 | 89.22 | 95.60 | 97.34 | 98.21 | [0.39, 1.41] |
| | **more + less** | 1.5, 1.5 | 89.22 | **96.09** | **97.92** | **98.79** | [0.91, 2.03] |

Caveats: the simulated user knows the target and always marks; CIRR val is the public test set.

**Zero-shot trio** (Qwen3-Emb + BGE-VL-large + base, equal weights; used for the error analysis and `report/figures/examples`): all queries R@1 53.26 / R@10 89.72; 616 queries that mention a number 57.95 / 91.88; 124 negation queries (submission parser) 44.35 / 84.68.

**Demo timing** (lite app: BGE-VL-large + base + SigLIP-base, all zero-shot, 0.780B; 2,297 images): 190–390 ms per search in the browser on the RTX 5060 Laptop, about 1.95 s on CPU. Browser test `scripts/demo_browser.py`: 20/20.

**Parser.** The app now uses `parse_constraints` (coordination, "black and white" kept whole). `extract_negations` stays frozen, because the submissions depend on it.

**Timing correction.** §12's 2.24 s/query re-rank counts only the ~15 new pairs per query (the rest were cached). A full top 20 costs 20 × 178 ms = 3.56 s, so P5 takes about 3.9 s/query with stage 1, and Sub #10 (about 172 ms/query) is about 23× faster, not the 15× or 17× stated earlier.

**Latency of P10, revised 2026-12-31.** The report now counts the measured SigLIP2 cost of a new reference image and text (34.6 + 3.4 ms) instead of a 20 ms guess: P10 about 190 ms, P5 about 371 ms + 3.56 s = 3.93 s, still about 20×. The Combiner itself was not timed.

**Error of R@1.** Binomial standard error at 60.92% on 4,181 queries: 0.75 points.
