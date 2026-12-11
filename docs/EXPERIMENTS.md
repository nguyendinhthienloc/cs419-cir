# Experiment log

Running record of decisions, runs and results, kept for the technical report. Newest entries go at the bottom of each section.
All runs are **training-free** (no fine-tuning). Colab does inference, indexing and hyper-parameter search only.

## 0. Setup (2026-12-11)

| Item | Value |
|---|---|
| Task data | Codabench `cirr-public-data.zip`: `public-inputs` = CIRR val (4,181 queries, 2,297 images, 0 multi-image queries), `train-data` = 28,225 CIRR train queries with gt |
| Image source | HF `royokong/cirr_imgs` (val split, 2,297 images; ids match the Codabench `images.csv` exactly) |
| Local labels | Official CIRR `cap.rc2.val.json` (public): gt + `img_set` subsets for Recall_subset |
| Compute | Google Colab Pro, NVIDIA **L4 (23 GB)**, torch 2.14 + cu130, transformers 5.27. Dev and smoke tests on a local RTX 5060 Laptop (8 GB) |
| Storage | Google Drive `MyDrive/cs419-cir/{data,cache,outputs}`; code in the private GitHub repo `cs419-cir` |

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
