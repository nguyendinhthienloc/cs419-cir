# CIR landscape 2025–2026: training data, small models, SOTA, and what to do next

Agent H research note, 2026-12-11. Sources are primary (arXiv, HF cards and API metadata, official repos). Parameter counts come from the HF safetensors metadata unless marked otherwise. **[UNVERIFIED]** marks claims I could not confirm from a primary source. Expected gains in section 4 are **estimates**, not measurements.

## Executive summary

- **Data.** The strongest open, downloadable, permissively licensed CIR training set today is still **MegaPairs** (26M pairs, annotations CC-BY-4.0/MIT, Recap-DataComp images). It is what BGE-VL was trained on, and its paper shows that 0.5M pairs already beat MagicLens trained on 36.7M. The best-reported fully synthetic set, **CIRHS** (535K, 2025), is **still not released**. **MTCIR** (3.4M, CoLLM/CVPR'25) is on HF but CC-BY-**NC**. For PinPoint-style instructions (swap, add/remove, colour/material), **image-editing triplet sets** are new and usable. UniCVR (2026) trained on 1.5M AnyEdit triplets. Open ones: OmniEdit-1.2M (MIT), AnyEdit-2.5M and UltraEdit-4M (CC-BY-4.0), ImgEdit (Apache-2.0). **MERIT** (Apache-2.0, 320K product queries with interleaved multi-image conditions) is the only sizeable open training set with **multi-image queries**, which PinPoint has (13.4% of queries).
- **PinPoint.** The paper and repo give **no training-data recommendation**: all baselines are zero-shot. The paper's own suggestions are multi-positive training, explicit negatives, and interleaved multi-image data. Its key findings: CIR-trained models beat CLIP by a wide margin; MMRet = BGE-VL is the best open retriever family (BGE-VL-large (CLIP-L) mAP@10 0.178, best non-MLLM); MLLM yes/no re-ranking raises mAP@10 by 30–50% relative; multi-image queries are 48–72% worse for every method. PinPoint images are CC BY 2.0 web images, so datasets built on Open Images or Flickr carry some **image-overlap** risk. Label leakage is not possible this way.
- **Models.** The most important new model is **Qwen3-VL-Embedding-2B** (Jan 2026, Apache-2.0, 2.13B, native `qwen3_vl` architecture). On CIRR val it gets **R@1 48.3 zero-shot**, against 42.8 for BGE-VL-large, measured on the same split by an independent paper. With a query-side LoRA on CIRR train it reaches **R@1 55.0 on val and 53.6 on test**. That single 2B model beats our whole 3.96B fusion (51.5). Its sibling **Qwen3-VL-Reranker-2B** (2.13B) is a purpose-trained multimodal re-ranker. Both cannot fit in the 4B budget alongside SigLIP2. Other new small VLMs: Qwen3.5-0.8B/2B (Feb 2026), InternVL3.5-1B/2B, MiniCPM-V-4.6 (1.3B), MiniCPM-V-4.7-1B (1.55B), LFM2.5-VL-1.6B. Gemma-4-E2B/E4B and Qwen3-VL-4B / Qwen3.5-4B exceed the budget once all their parameters are counted.
- **SOTA at ≤4B.** Supervised CIRR test R@1 is about 52–55. SPRC 51.96, TME 53.42, ConeSep 53.06, INTENT 53.37 and CoAlign 54.07 are all BLIP-2/EVA-G at roughly 1–2B. A LoRA-tuned Qwen3-VL-Emb-2B gets 53.61, or 54.73 with RGCC calibration. Methods above 4B reach 55.5–56.6 (ReCALL, FactEmbed at 7B). Among zero-shot models at ≤4B, BGE-VL-large leads CIRR (38.0) and CIRCO (39.2 mAP@5). Training-free agentic methods (WISER, CoTMR, LDRE, OSrCIR) rely on 7B–72B or GPT models, so they don't fit our budget.
- **Recommendation, in priority order.**
  1. Add MegaPairs plus a filtered editing-triplet subset to the Combiner training data.
  2. Test **Qwen3-VL-Embedding-2B** in place of Qwen2-VL-2B. First zero-shot, then with a query-side LoRA on CIRR train plus MegaPairs against frozen gallery embeddings.
  3. Keep a re-ranker for PinPoint. Compare Qwen3-VL-Reranker-2B, Qwen2-VL yes/no, and a smaller VLM.
  4. Use MERIT for multi-image composition.

---

## 1. CIR training datasets (newest first, then classic)

Leakage columns:
- **CIRR/NLVR2**: could the data contain CIRR val images or queries?
- **PinPoint**: could the data contain PinPoint corpus images? PinPoint images are "publicly available" web images, CC BY 2.0 per the repo, and their source is not stated.

| Dataset (paper) | Size | Image source | License | Download today | Leakage risk: CIRR / NLVR2 | Leakage risk: PinPoint | Reported effect |
|---|---|---|---|---|---|---|---|
| **MegaPairs** ([2412.14475](https://arxiv.org/abs/2412.14475), ACL'25) | 26.2M (query, target) pairs; ~15.2M in the repack | Recap-DataComp-1B subset (20M images) | HF tag CC-BY-4.0. BGE-VL cards say annotations are MIT and images CC-BY-4.0 | [`JUNJIE99/MegaPairs`](https://huggingface.co/datasets/JUNJIE99/MegaPairs) (**gated: auto, the user must accept the terms**). Third-party Arrow repack [`86Cao/MegaPairs-Standard`](https://huggingface.co/datasets/86Cao/MegaPairs-Standard) (~700 GB, negatives stored as paths only) | Low. Web crawl. The paper says nothing about excluding NLVR2/COCO **[UNVERIFIED]** | Low–medium (Common Crawl can contain the same web images) | MMRet-L (0.43B) zero-shot: CIRR test R@1 38.0, CIRCO mAP@5 39.2. 0.5M pairs (<2% of MagicLens data) already beat MagicLens-B. Performance keeps rising with scale |
| **CIRHS** ([2507.05970](https://arxiv.org/abs/2507.05970), v3 Oct 2025) | 534,758 triplets | Fully synthetic (Qwen2.5-32B prompts, FLUX.1-dev image pairs, Qwen2.5-VL-32B filter) | MIT (repo) | **Not released.** [JThuge/CIRHS](https://github.com/JThuge/CIRHS) says "full data after acceptance" (repo updated 2026-07) | None (synthetic) | None | CoAlign (BLIP-2 ViT-G) zero-shot CIRR R@1 41.17 / R@5 71.68, CIRCO mAP@5 23.47. With 100K samples each it beats WebVid-CoVR, LaSCo and ST18M. Saturates around 300K |
| **MTCIR** (CoLLM, [2503.19910](https://arxiv.org/abs/2503.19910), CVPR'25) | 3.4M samples, 17.7M modification texts | LLaVA-Pretrain images (LAION/CC/SBU 558K) | **CC-BY-NC-4.0** | [`chuonghm/MT-CIR`](https://huggingface.co/datasets/chuonghm/MT-CIR) (annotations; images from `liuhaotian/LLaVA-Pretrain`) | Low | Low–medium | "Up to 15%" improvement (paper). Also releases Refined-CIRR/FashionIQ eval sets |
| **AnyEdit** ([2411.15738](https://arxiv.org/abs/2411.15738)) used as CIR data by **UniCVR** ([2604.20318](https://arxiv.org/abs/2604.20318)) | 2.49M edit triplets (UniCVR used 1.5M after filtering) | Real source images plus a generated edit | CC-BY-4.0 | [`Bin1117/AnyEdit`](https://huggingface.co/datasets/Bin1117/AnyEdit) (~300 GB) | Low (sources include COCO **[UNVERIFIED]**) | Low–medium | One of four sources in UniCVR's 3.5M mix (with LLaVA-Pretrain, Fashion200K and FiGMaQ). UniCVR (32B) zero-shot CIRR R@1 40.1, or 47.9 with re-ranking. No per-source ablation read **[UNVERIFIED]** |
| **OmniEdit-Filtered** (TIGER-Lab) | 1.2M | Real plus edited | MIT | [`TIGER-Lab/OmniEdit-Filtered-1.2M`](https://huggingface.co/datasets/TIGER-Lab/OmniEdit-Filtered-1.2M) | Low | Unknown | Not evaluated for CIR in any paper I found |
| **UltraEdit** | ~4M (500K subset available) | Real plus edited | CC-BY-4.0 | [`BleachNick/UltraEdit_500k`](https://huggingface.co/datasets/BleachNick/UltraEdit_500k) | Low | Unknown | Not evaluated for CIR |
| **ImgEdit** | ~1.2M | Real plus edited | Apache-2.0 | [`sysuyy/ImgEdit`](https://huggingface.co/datasets/sysuyy/ImgEdit) | Low | Unknown | Not evaluated for CIR |
| **Pico-Banana-400K** (Apple, 2025) | ~257K single-turn SFT, 56K preference, 72K multi-turn | **Open Images** (CC BY 2.0, Flickr) plus Nano-Banana edits | **CC-BY-NC-ND-4.0** | Apple CDN manifests ([repo](https://github.com/apple/pico-banana-400k)); source images via Open Images | Low | **Medium**: same CC BY 2.0 Flickr pool as PinPoint's licence | Not evaluated for CIR. ND licence forbids redistribution of derivatives |
| **MERIT** ([2506.03144](https://arxiv.org/abs/2506.03144)) | 320K queries, 135K products, 5 languages, 7 product categories, **interleaved multi-image conditions** | E-commerce product images | Apache-2.0 | [`WeiChow/merit`](https://huggingface.co/datasets/WeiChow/merit) (~190 GB; train 135K products) | None | Low–medium (product photos) | Only open training set matching PinPoint's multi-image queries. PinPoint lists it as a related benchmark |
| **FACap** ([2507.07135](https://arxiv.org/abs/2507.07135), 2025) | 227,680 fashion triplets | DeepFashion-MultiModal and other fashion sets | Not stated | [Repo](https://github.com/fgxaos/facap-sigir25-gennext): "code will be released soon". Data availability **[UNVERIFIED]** | None | Low | Pre-training on FACap improves FashionIQ for FashionBLIP-2 |
| **MTST** ([2504.05316](https://arxiv.org/abs/2504.05316), 2025) | Generated by a trained modification-text generator | Image pairs | ? | No release found **[UNVERIFIED]** | | | "Competitive" CIRR/FIQ |
| InstructCIR data ([2504.00812](https://arxiv.org/abs/2504.00812)) | LLM-generated from image-only collections | | ? | No release found **[UNVERIFIED]** | | | Zero-shot SOTA claim on CIRR/FIQ (2025) |
| **LaSCo** (AAAI'24) | 389,305 triplets / 121,479 images | COCO (VQA2.0) | MIT (repo) | [levymsn/LaSCo](https://github.com/levymsn/LaSCo) + COCO images | None (but COCO is CIRCO's source) | Low | Weaker than WebVid-CoVR on 100K-sample training (CoAlign Table 5: CIRR R@5 63.2 vs 67.3) |
| **WebVid-CoVR / CC-CoIR** (CoVR-2, TPAMI'24) | 1.64M video triplets; CC-CoIR 3.3M image triplets | WebVid frames; CC3M (many dead URLs) | MIT ([`lucas-ventura/WebVid-CoVR`](https://huggingface.co/datasets/lucas-ventura/WebVid-CoVR)) | WebVid-CoVR on HF (needs video frames); CC-CoIR via the [project page](https://imagine.enpc.fr/~ventural/covr/) | Low | Low | Best natural-image source in CoAlign's 100K comparison (CIRR R@5 67.3) |
| **SynthTriplets18M** (CompoDiff) | 18.8M | Generated (editing) | No licence tag on HF | [`navervision/SynthTriplets18M`](https://huggingface.co/datasets/navervision/SynthTriplets18M) | None | None | Weakest in CoAlign's comparison (CIRR R@5 60.0). Editing artefacts |
| Laion-CIR-Template / LLM (TransAgg) | ~32K | LAION | ? | Via TransAgg repo **[UNVERIFIED]** | | | Small |
| **CIRR train** (in use) | 28,225 triplets / 16,939 images | NLVR2 | NLVR2 terms | Already used | SHA-256 audit: **25 of 2,297 CIRR val images are byte-identical to train images** ([2612.03666](https://arxiv.org/abs/2612.03666)) | | Our Combiner: val R@1 43.6 |
| **FashionIQ** train | ~18K triplets (3 categories) | Amazon product photos | Research | HF mirrors, e.g. [`NeuralSurvivor/FashionIQAndShoe`](https://huggingface.co/datasets/NeuralSurvivor/FashionIQAndShoe) (licence unclear) | None | Low (fashion domain matches) | In-domain for PinPoint's Fashion category |
| **Shoes** | ~10K | Product photos | Research | Same mirror as above | None | Low | Small |
| **CIRCO** | val 220 / test 800 queries, **no train split** | COCO unlabeled 2017 | | Eval only | | | Use only as a held-out multi-positive dev set |
| Real-CIRR / Real-FashionIQ (2026) | 75K / 85K noisy triplets | CIRR/FIQ queries with web-retrieved targets | CC-BY-NC-4.0 | [`xuzhaopan/Real-CIRR_Real-FashionIQ`](https://huggingface.co/datasets/xuzhaopan/Real-CIRR_Real-FashionIQ) | Built on CIRR **train** queries | | Robust-learning research, not a quality gain |
| CIRCLED (multi-turn, 2026) | | Extends FashionIQ, CIRR and CIRCO | | | **Do not use.** It extends CIRR, possibly including val **[UNVERIFIED]** | | |

**What PinPoint says about training** ([paper 2603.04598](https://arxiv.org/abs/2603.04598), [repo](https://github.com/pinterest/pinpoint-dataset)):
- All 20+ baselines are evaluated zero-shot ("no PinPoint-specific training").
- The repo gives no training-data recommendation or restriction. Code is Apache-2.0 and data CC BY 4.0.
- It flags CIRR's "instruction leakage": text-only retrieval solves many CIRR queries. This matches our ablation, where the instruction alone gives R@1 36.4.
- It recommends future training with multiple positives, explicit negatives, interleaved multi-image queries and linguistically diverse (paraphrased) instructions.
- Instruction types are Explore, Swap, **Negation**, Context Fit and Complement. No open CIR training set targets negation. That has to be synthesized.
- I did not open or download any PinPoint labels.

## 2. Small models by role

### 2(a) Composed-query embedders

CIRR numbers come from different protocols. "val (ours)" is our 2,297-image gallery. "M-BEIR" is CIRR val queries with a 21.5K pool that includes train images. "test" is the official server.

| Model | Params | License | CIRR | CIRCO | Trained on CIRR? | HF / loads on transformers 5.x |
|---|---|---|---|---|---|---|
| BGE-VL-base (MMRet-B) | 0.150B | MIT | test R@1 36.1; val (ours) 42.1 | mAP@5 34.3 | **No** (MegaPairs only) | Yes. Remote code breaks on 5.27; load as `CLIPModel` (done) |
| BGE-VL-large (MMRet-L) | 0.428B | MIT | test 38.0; val (ours) 42.7; val 42.76 in [2612.03666](https://arxiv.org/abs/2612.03666). **PinPoint mAP@10 0.178** | 39.2 | No | As above |
| BGE-VL-MLLM-S1/S2, BGE-VL-v1.5 | 7.57B | MIT | test R@1 46.7 (MMRet-MLLM); PinPoint 0.224 (S1) | 42.2 | S2 fine-tuned on MMEB | Too big |
| BGE-VL-Screenshot | 3.75B (Qwen2.5-VL-3B) | MIT card (base model has Qwen licence) | Not reported | | | Remote code; too big with anything else |
| **Qwen3-VL-Embedding-2B** ([2601.04720](https://arxiv.org/abs/2601.04720)) | **2.128B** | Apache-2.0 | **val R@1 48.27 zero-shot** (shared-split re-eval in [2612.03666](https://arxiv.org/abs/2612.03666)); M-BEIR R@10 64.6 ([2605.14787](https://arxiv.org/abs/2605.14787)); **LoRA on CIRR train: val R@1 54.96, test 53.61**; + RGCC test 54.73 | CIRR-tuned, zero-tuning CIRCO test mAP@10 43.2 to 43.7 | Training data is "curated public + proprietary" and not listed. **Probably includes MMEB-train, which contains CIRR train [UNVERIFIED]**; val queries are not in any train set | Yes: arch `Qwen3VLForConditionalGeneration`, no `auto_map`; pooling and prompts from the [GitHub](https://github.com/QwenLM/Qwen3-VL-Embedding) / sentence-transformers |
| **Qwen3-VL-Reranker-2B** | 2.128B | Apache-2.0 | No CIR number published **[UNVERIFIED]** | | Unknown | Native arch; yes/no-logit style re-ranker for mixed-modal (query, doc) |
| GME-Qwen2-VL-2B | 2.209B | Apache-2.0 | M-BEIR R@10 64.4; our 50-q R@1 34 | | **Yes** (paper lists CIRR) | Remote code; we re-implemented it on the built-in class |
| VLM2Vec-V2 (Qwen2-VL-2B) | ~2.2B | Apache-2.0 | M-BEIR R@10 55.0 | | Yes (MMEB-train has CIRR) | Native arch |
| Ops-MM-embedding-v1-2B | 2.209B | Apache-2.0 | Not found | | Unknown | Native arch |
| UniME-V2-Qwen2VL-2B | 2.209B | Apache-2.0 | Not found | | MMEB-train (so CIRR train) **[UNVERIFIED]** | Native arch |
| LLaVE-0.5B / 2B | 0.89 / 1.95B | Apache-2.0 | Not found | | MMEB-train | `LlavaQwenForCausalLM`: needs LLaVA-NeXT code |
| MoCa-Qwen25VL-3B | 3.75B | MIT | Not found | | | Custom class; too big |
| jina-embeddings-v4 | **3.75B** | **Qwen Research License (non-commercial)** | Not found | | | Remote code; too big |
| jina-embeddings-v5-omni-small / nano (Apr 2026) | 1.63B / 0.99B | **CC-BY-NC-4.0** | Not found | | | Remote code |
| llama-nemotron-embed-vl-1b-v2 | 1.68B | NVIDIA licence ("other") | Not found (document retrieval) | | | Remote code |
| E5-V (8B), mmE5 (11B), MM-Embed (8.2B, NC), LamRA-Ret (8.3B; val R@1 47.69), RzenEmbed (8.3B), e5-omni-3B (4.70B), omni-embed-nemotron-3b (4.70B) | >4B | | | | | Over budget |
| MagicLens-B/L (CLIP or CoCa) | ~0.15–0.4B **[UNVERIFIED]** | Apache-2.0 (JAX) | test R@1 33.3 (CoCa-L); PinPoint 0.155 (CLIP-L) | 34.1 | No; 36.7M web triplets (not released) | JAX only; unofficial PyTorch port (`mat0k/magiclens-base-pytorch`) |
| ColPali-style multi-vector retrievers | | | Built for document pages, not CIR | | | Not recommended |

### 2(b) Small VLMs for captioning or re-ranking

None of these has a published CIR captioning or re-ranking number at this size. **Measure on 500 val queries before switching.** Our own bake-off found Qwen3-VL-2B captions retrieve worse than Qwen2-VL-2B (R@1 16.4 vs 19.2).

| Model | Params (HF) | License | Released | Native in transformers 5.x (no `auto_map`) | Fits next to SigLIP2 + BGE-VL (≤4B)? |
|---|---|---|---|---|---|
| Qwen2-VL-2B-Instruct (current) | 2.209B | Apache-2.0 | 2024 | Yes | Yes (current stack 3.96B) |
| Qwen3-VL-2B-Instruct | 2.128B | Apache-2.0 | 2025-10 | Yes | Yes |
| Qwen3-VL-4B-Instruct | 4.438B | Apache-2.0 | 2025-10 | Yes | **No** |
| **Qwen3.5-0.8B** | 0.873B | Apache-2.0 | 2026-02 | Yes (`qwen3_5`) | Yes. Frees ~1.3B |
| Qwen3.5-2B | 2.274B | Apache-2.0 | 2026-02 | Yes | Yes (barely) |
| Qwen3.5-4B | 4.660B | Apache-2.0 | 2026-02 | Yes | No |
| InternVL3.5-1B-HF / 2B-HF | 1.061B / 2.348B | Apache-2.0 | 2025-08 | Yes (`internvl`) | Yes |
| InternVL3.5-4B | 4.732B | Apache-2.0 | | | No |
| SmolVLM2-2.2B | 2.247B | Apache-2.0 | 2025-02 | Yes | Yes |
| MiniCPM-V-4.6 | 1.300B | Apache-2.0 | 2026-04 | Config has no `auto_map`, so probably native **[UNVERIFIED]** | Yes |
| MiniCPM-V-4.7-1B | 1.554B | Apache-2.0 | 2026-10 | Same as above **[UNVERIFIED]** | Yes |
| LFM2.5-VL-1.6B / 3B | 1.597B / 3.123B | LFM Open License ("other") | 2026 | 1.6B native; 3B has `auto_map` | 1.6B yes |
| Gemma-3n-E2B / Gemma-4-E2B / E4B | 5.44B / 5.12B / 8.00B stored | Gemma / Apache-2.0 | 2025 / 2026-03 | Yes | **No** if all stored params count ("E2B" means 2B *effective*) |
| Phi-4-multimodal | 5.57B | MIT | 2025-02 | Remote code | No |
| Qwen3-VL-Reranker-2B | 2.128B | Apache-2.0 | 2026-01 | Yes | Yes, but replaces the captioner |

### 2(c) Image–text encoders (gallery / retrieval tower)

No paper reports these as the gallery tower in a CIR pipeline at our scale, except PE-Core-G in UniCVR (32B system).

| Model | Params | License | Load |
|---|---|---|---|
| SigLIP2-so400m-patch14-384 (current) | 1.136B | Apache-2.0 | transformers native |
| SigLIP2-so400m-patch16-naflex | 1.136B | Apache-2.0 | native (`Siglip2Model`) |
| SigLIP2-large-patch16-256 | 0.882B | Apache-2.0 | native. Saves 0.25B |
| SigLIP2-base-patch16-224 | ~0.375B **[UNVERIFIED]** | Apache-2.0 | native |
| SigLIP2-giant-opt-patch16-384 | 1.872B | Apache-2.0 | native |
| PE-Core-L14-336 | ~0.67B (fp32 file 2.68 GB) | Apache-2.0 | open_clip / timm (`timm/PE-Core-L-14-336`) |
| PE-Core-bigG-14-448 | ~2.42B (fp32 file 9.68 GB) | Apache-2.0 | open_clip; UniCVR's gallery encoder |
| MetaCLIP 2 worldwide b16-384 / huge-378 / giant-378 | 0.586 / 1.859 / 3.631B | **CC-BY-NC-4.0** | native (`metaclip_2`). PinPoint's CLIP baseline (combined mAP@10 0.044) |
| AIMv2-large-patch14-224-lit | 0.437B | **apple-amlr** (research only) | remote code |
| FG-CLIP2-so400m / base | 1.154B / 0.384B | Apache-2.0 | remote code. Fine-grained attribute alignment; CIR value untested |

## 3. Current SOTA on CIRR test and CIRCO

### Supervised (trained on CIRR train), CIRR **test**

| Method | Backbone (approx. size) | R@1 | R@5 | R@10 | Rsub@1 | Key trick |
|---|---|---|---|---|---|---|
| CoVR-2 (TPAMI'24) | BLIP-2 | 50.43 | 81.08 | 88.89 | 76.75 | Pre-train on WebVid-CoVR / CC-CoIR |
| SPRC (ICLR'24) | BLIP-2 Q-Former, ViT-G (~1.2B **[UNVERIFIED]**) | 51.96 | 82.12 | 89.74 | 80.65 | Sentence-level prompts generated from reference and text |
| ConeSep / Air-Know (CVPR'26) | BLIP-2 | 53.06 / 51.97 | 83.45 / 82.25 | | 81.23 / 79.21 | Robustness to noisy triplets |
| INTENT (AAAI'26) | EVA-G + Q-Former | 53.37 | 83.16 | | 80.24 | Noise mitigation |
| TME (CVPR'25) | EVA-G + Q-Former | 53.42 | 82.99 | 90.24 | 81.04 | |
| Qwen3-VL-Emb-2B + LoRA ([2612.03666](https://arxiv.org/abs/2612.03666)) | **2.13B** | 53.61 | 83.52 | | 77.90 | LoRA r=16 on LM layers, frozen vision, 4 epochs |
| + RGCC (Dec 2026) | 2.13B + 1.35M | 54.73 | 84.02 | | 80.07 | Low-rank query residual plus offline gallery calibration |
| CoAlign (2025) | BLIP-2 ViT-G | 54.07 | 83.81 | 91.13 | 80.87 | Global and local alignment; CIRHS pre-training |
| ReCALL (CVPR'26) | Qwen2.5-VL-7B | 55.52 | 84.07 | 91.83 | 81.49 | Recalibrating MLLM capability loss (>4B) |
| FactEmbed (Nov 2026) | Qwen2.5-VL-7B | 56.60 | 84.87 | 91.78 | 81.86 | Factorized latents; same-pass re-ranking (>4B) |

For reference, our system scores R@1 51.5 on CIRR **val**. Val numbers usually run higher than test: BGE-VL-L is 42.7 on val and 38.0 on test.

### Zero-shot, trained on non-CIRR data (CIRR test R@1 / CIRCO test mAP@5)

| Method | Size | CIRR R@1 | CIRCO mAP@5 | Key trick |
|---|---|---|---|---|
| MagicLens (CoCa-L) | ~0.4B | 33.3 | 34.1 | 36.7M web triplets |
| MMRet-Base / **BGE-VL-base** | 0.15B | 36.1 | 34.3 | MegaPairs |
| MMRet-Large / **BGE-VL-large** | 0.43B | 38.0 | **39.2** | MegaPairs |
| CoAlign (zero-shot) | BLIP-2 ViT-G | 41.17 | 23.47 | CIRHS synthetic |
| FiRE | BLIP-3 (~4.6B **[UNVERIFIED]**) | 43.33 | 31.03 | Pseudo-triplets |
| MMRet-MLLM | 7.57B | 46.7 | 42.2 | |
| UniCVR, stage I / + re-rank | 32B + PE-G | 40.1 / 47.9 | 35.0 / 43.1 | Multi-source 3.5M incl. AnyEdit; MLLM re-rank of top 20–40 |

### Training-free zero-shot (CIRR test R@1, CIRCO test mAP@5, ViT-G/14 retriever)

| Method | Reasoner | CIRR R@1 | CIRCO mAP@5 |
|---|---|---|---|
| CIReVL (ICLR'24) | GPT-3.5 | 34.65 | 26.77 |
| LDRE (SIGIR'24) | GPT-3.5 | 36.15 | 31.12 |
| OSrCIR (CVPR'25) | GPT-3.5 / MLLM | 37.26 | 30.47 |
| CoTMR (ICCV'25) | Qwen2-VL-72B | 36.36 | 32.23 |
| G-MIXER | GPT-4o | 39.18 | 31.79 |
| IP-CIR (CVPR'25) | Generated proxy image | 39.25 | 32.75 |
| WISER (2026) | BAGEL + Qwen2.5-VL-7B + GPT-4o | 49.54 | 36.53 |

None of these fits "open weights and ≤4B". With a 3B verifier, WISER's CIRCO mAP@5 falls from about 35 to 27.5 (its ablation). Other 2026 training-free papers (Paracosm, DeliCIR, MulVec, SoFT) were not checked number by number **[UNVERIFIED]**.

Relevant tricks for us:
- **SoFT** ([2512.20781](https://arxiv.org/abs/2512.20781)): an MLLM extracts must-have and must-avoid constraints for soft filtering. It adds 12.9 R@5 on CIRR on top of CIReVL and targets PinPoint's explicit negatives and Negation instructions.
- **Score calibration and QB-Norm** ([2612.03666](https://arxiv.org/abs/2612.03666)): about +1 R@1 with no online cost.
- **[2605.14787](https://arxiv.org/abs/2605.14787)**: 83.6% of CIRR queries are solvable by a single modality (53.8% text only). CIRR gains may not transfer to PinPoint.

## 4. Recommendations (data first, then models)

Budget arithmetic: current stack = Qwen2-VL-2B 2.209 + SigLIP2 1.136 + Combiner 0.035 + BGE-VL-L 0.428 + BGE-VL-B 0.150 = **3.958B**.

| # | Action | Params after | Cost on 1×L4 | Expected gain (estimate) |
|---|---|---|---|---|
| 1 | **MegaPairs into the Combiner.** Stream 100–300K pairs from `JUNJIE99/MegaPairs` (the user accepts the HF terms) or the Arrow repack. Encode with frozen SigLIP2 (image) and SigLIP2-text (the instruction field). Train the Combiner on a CIRR train + MegaPairs mix (e.g. 1:2), and keep model selection on CIRR train-dev plus a MegaPairs dev slice | 3.958B (no change) | Encoding at ~35 ms/image (our measurement) means ~1 h per 100K images. Training minutes | CIRR val: about 0 to +2 R@1, since BGE-VL already holds MegaPairs knowledge. **PinPoint: main benefit**, by reducing overfitting to CIRR's text bias |
| 2 | **Edit-style and negation data.** 50–100K OmniEdit (MIT) or AnyEdit (CC-BY-4.0) triplets, filtered to swap, colour, material, add and remove edits. Add 10–20K synthesized **negation** instructions ("same but without X") made by the VLM from MegaPairs pairs. Add FashionIQ train (18K) for fashion vocabulary. Prefer non-Open-Images sources to limit PinPoint overlap | No change | ~1 h encoding | CIRR: about 0. PinPoint Swap/Negation/Fashion: positive but unquantified. Editing data alone is weaker than natural pairs (ST18M result), so keep it a minority (≤20%) |
| 3 | **Swap Qwen2-VL-2B for Qwen3-VL-Embedding-2B** as a fourth retriever. Step 1: zero-shot on full val (~10–15 min) and z-score fusion with the SigLIP block and BGE-VL. Step 2: query-side LoRA (r=16, ~17M params) on CIRR train + MegaPairs subset against **frozen, cached gallery embeddings**, with full-gallery InfoNCE like our Combiner, at reduced max_pixels | 2.128 + 1.136 + 0.035 + 0.428 + 0.150 = **3.877B** | Step 1 under 30 min. Step 2: 2–4 h on an L4 at ~200K max_pixels **[estimate]** | Zero-shot alone is ~48 val R@1, so fused maybe 53–56. With LoRA (55 alone) fused maybe 56–60. **Loses** the HyDE caption (+1.4 R@1) and the Qwen2-VL re-ranker (+8 R@1 on 500 q) |
| 4 | **Keep a re-ranker** (PinPoint reports +30–50% mAP@10 from re-ranking, and explicit negatives). Options within budget: (a) after #3, check whether Qwen3-VL-Embedding-2B can still answer yes/no with its LM head (**unknown**, cheap test). (b) Drop SigLIP2 (1.136B) and re-base the Combiner on BGE-VL-L or Qwen3-VL-Emb features, then add **Qwen3.5-0.8B** (0.873B) or **InternVL3.5-1B** (1.061B) as captioner and yes/no re-ranker: 2.128 + 0.873 + 0.428 + 0.150 + 0.035 = **3.61B**. (c) Without #3, replace Qwen2-VL-2B with **Qwen3-VL-Reranker-2B** (3.877B), which loses the caption term | ≤4B in every case | Re-ranking costs ~3.6 s/query at top-20 with a 2B model; a 0.8B model should be about 2–3× faster **[estimate]** | Re-ranking gave +8 R@1 on 500 val queries for us. Expect a similar or larger effect for PinPoint mAP@10 |
| 5 | **Multi-image queries (PinPoint 13.4%).** Train the Combiner with 2-image inputs (mean or attention over two reference embeddings plus text) on a MERIT English subset. At inference, caption both images with the VLM and fuse | No change | MERIT is ~190 GB; download a subset of shards | PinPoint multi-image mAP is 48–72% below single-image for every method. Even simple handling should help; size unknown |
| 6 | **Cheap calibration.** QB-Norm or query-residual calibration, and SoFT-style must-avoid penalties from the VLM | No change | Minutes | About +0.5 to +1 R@1 on CIRR (RGCC table); negatives on PinPoint |

**Do not use:**
- MTCIR or Pico-Banana if the course forbids non-commercial (NC) licences. Check with the instructor.
- CIRCLED or any dataset derived from CIRR val.
- GME / VLM2Vec / UniME as extra retrievers. They are over budget next to a 2B VLM, and they saw CIRR train, which removes much of the zero-shot transfer benefit for PinPoint.
- Any 4B VLM (Qwen3-VL-4B, Qwen3.5-4B, InternVL3.5-4B). Each exceeds 4B on its own once all parameters are counted.
- Gemma-4-E2B / E4B. Stored parameters are 5.1B and 8.0B.

**Open items for the user to decide:**
- Accept the MegaPairs HF terms (gated) yourself.
- Confirm whether NC-licensed data is allowed.
- Decide whether de-duplicating training images against the PinPoint *corpus images* (no labels) is permitted by the rules, given the CC BY 2.0 / Open Images overlap risk.

## Sources

- PinPoint: https://arxiv.org/abs/2603.04598 · https://github.com/pinterest/pinpoint-dataset
- MegaPairs: https://arxiv.org/abs/2412.14475 · https://huggingface.co/datasets/JUNJIE99/MegaPairs · https://huggingface.co/datasets/86Cao/MegaPairs-Standard · https://huggingface.co/BAAI/BGE-VL-large
- CIRHS / CoAlign: https://arxiv.org/abs/2507.05970 · https://github.com/JThuge/CIRHS
- CoLLM / MTCIR: https://arxiv.org/abs/2503.19910 · https://huggingface.co/datasets/chuonghm/MT-CIR
- UniCVR: https://arxiv.org/abs/2604.20318 · AnyEdit: https://huggingface.co/datasets/Bin1117/AnyEdit
- OmniEdit: https://huggingface.co/datasets/TIGER-Lab/OmniEdit-Filtered-1.2M · UltraEdit: https://huggingface.co/datasets/BleachNick/UltraEdit_500k · ImgEdit: https://huggingface.co/datasets/sysuyy/ImgEdit · Pico-Banana-400K: https://github.com/apple/pico-banana-400k
- MERIT: https://huggingface.co/datasets/WeiChow/merit (arXiv 2506.03144)
- FACap: https://arxiv.org/abs/2507.07135 · https://github.com/fgxaos/facap-sigir25-gennext
- LaSCo: https://github.com/levymsn/LaSCo · CoVR-2: https://arxiv.org/abs/2308.14746 · https://huggingface.co/datasets/lucas-ventura/WebVid-CoVR
- SynthTriplets18M: https://huggingface.co/datasets/navervision/SynthTriplets18M
- Real-CIRR: https://huggingface.co/datasets/xuzhaopan/Real-CIRR_Real-FashionIQ
- Qwen3-VL-Embedding / Reranker: https://arxiv.org/abs/2601.04720 · https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B · https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B
- RGCC (Qwen3-VL-Emb-2B CIR numbers, CIRR val/train dupes): https://arxiv.org/abs/2612.03666
- CIR shortcut audit (11 embedders): https://arxiv.org/abs/2605.14787
- ReCALL: https://arxiv.org/abs/2602.01639 · FactEmbed: https://arxiv.org/abs/2611.05193 · WISER: https://arxiv.org/abs/2602.23029 · SoFT: https://arxiv.org/abs/2512.20781
- Other papers seen (not deeply read): Paracosm 2602.00813, DeliCIR 2605.22478, CSMCIR 2601.03728, PACT 2609.31202, FoCo 2607.00374, InstructCIR 2504.00812, MTST 2504.05316, i-CIR 2510.25387
- Model metadata (params, licence, architecture): HF API `https://huggingface.co/api/models/<id>` for every model in section 2, queried 2026-12-11.
