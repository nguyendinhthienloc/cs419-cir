# PinPoint: the paper, everyone who reports on it, and what we can use

Agent I research note, 2026-12-12. Primary sources only, each claim with a URL. **[UNVERIFIED]** marks what I could not confirm. No PinPoint labels were downloaded or opened. I read the paper, the official repo's README, code and published `metrics.csv` (baseline scores only), and other teams' public READMEs.

## Executive summary

- **Two sets of PinPoint numbers exist, and they disagree.** The arXiv/CVPR paper reports BGE-VL-large (MMRet-CLIP-L) at mAP@10 **0.178** and the best system at **0.290**. The repo's released "licensed" version (109,600 CC BY 2.0 images, the version anyone can run, so very likely the course's private test) reports the same models at **0.110** and **0.170**. Read our `cir_landscape_2026.md` figure "BGE-VL-large 0.178" as a paper-version number. For the released data, expect ~0.11 for BGE-VL-large.
- **No peer-reviewed paper after PinPoint reports PinPoint results.** Semantic Scholar and OpenAlex each list 4 citing works. All 4 cite it only in related work (verified in the text for three, from the abstract for the fourth). The only third-party PinPoint numbers are **two other CS419 student repos** working under the same ≤4B rule. Their results are useful but not peer-reviewed, and one of them chose a checkpoint on PinPoint data.
- **The most transferable evidence is consistent across all three sources.** (1) An MLLM yes/no re-ranker adds about +30–35% relative mAP@10 and cuts hard-negative retrieval. (2) New 2B MLLM embedders (Qwen3-VL-Embedding-2B, WeMM-Embedding-2B) beat BGE-VL-large and even the 7.6B BGE-VL-MLLM. (3) Multi-image queries score about 4× lower for every method. (4) Text-proxy retrieval (a generated target description, i.e. our HyDE branch) is the strongest first stage in the paper.

---

## 1. The PinPoint paper

**Mahadev, Yuan, Poirson, Xue, Wu, Kislyuk. "PinPoint: Evaluation of Composed Image Retrieval with Explicit Negatives, Multi-Image Queries, and Paraphrase Testing." CVPR 2026, pp. 9742–9751.** arXiv [2603.04598](https://arxiv.org/abs/2603.04598) · repo [pinterest/pinpoint-dataset](https://github.com/pinterest/pinpoint-dataset) · [CVPR poster page](https://cvpr.thecvf.com/virtual/2026/poster/39850). Page numbers come from FactEmbed's bibliography ([2611.05193](https://arxiv.org/abs/2611.05193)); the CVF page returned 403 to me. The CVPR abstract may give 7,846 queries rather than 7,635, per a search snippet **[UNVERIFIED]**.

### 1.1 Task and data ([arXiv §3](https://arxiv.org/abs/2603.04598))

- Zero-shot CIR. Input: 1 or 2 reference images plus a text instruction. Output: a ranking over a **109,601-image** corpus (109,599/109,600 in the repo release).
- 7,635 base queries across **23 lifestyle domains** (Fashion, Beauty, Home Decor, food and others).
- Positives: **9.1** per query on average. Explicit hard negatives (visually similar distractors such as "red leather wallet" for "red leather handbag"): **32.8** per query.
- Multi-image queries: **13.4%** (always exactly 2 images). Each query has 6 paraphrases. Monk Skin Tone metadata is included.
- Instruction types: Explore, Swap, **Negation**, Context Fit, Complement.
- Construction: GPT-5, Claude and Gemini propose instructions and candidate descriptors, web images are scraped, three LLMs must agree unanimously, and humans verify every item. Humans rejected 37% of ~12.5K proposed queries.
- Category counts in the released metadata, as reported by another team's repo ([patrick-hwang/CS419_cir_pinpoint, docs/PLAN_H2_H3.md](https://github.com/patrick-hwang/CS419_cir_pinpoint)): Swap 3,398 · Context Fit 2,520 · Composition (= 2-image) 894 · **Negation 328** · Complement 307 · Explore 188. So **Swap plus Context Fit is 78%** of queries, while Negation is only 4.3% **[third-party count; I did not open the parquet]**.

### 1.2 Metrics ([arXiv §4.1](https://arxiv.org/abs/2603.04598); [evaluate.py](https://github.com/pinterest/pinpoint-dataset/blob/main/evaluate.py))

- **mAP@10** is the headline metric, computed over multiple positives.
- **mAP@10_noNeg** removes the explicit negatives from the ranked list and re-scores. ΔmAP is the gap between the two.
- **NegRecall@10**: the fraction of top-10 results that are explicit negatives (lower is better).
- **Linguistic sensitivity**: in the paper, the max–min mAP@10 range over the 6 paraphrases. In the released `evaluate.py` it is the range or std of P@10 across rows that share the same reference image(s).
- The released scorer also reports P@k, R@k, mAP@{1,5,10,50} and NegRecall@{1,5,10,50}.
- Submissions are ranked lists of up to 50 corpus signatures per query.

### 1.3 Baselines, paper version (arXiv Table 3; all zero-shot)

| Method | Params (approx.) | mAP@10 | mAP@10 no-hn | ΔmAP % ↓ | NegRecall@10 ↓ | Ling. sens. ↓ |
|---|---|---|---|---|---|---|
| Meta CLIP 2, image only | huge | 0.017 | 0.030 | 77.1 | 0.164 | 0.037 |
| Meta CLIP 2, text only | | 0.031 | 0.033 | 5.0 | **0.018** | 0.087 |
| Meta CLIP 2, SLERP | | 0.043 | 0.065 | 48.8 | 0.084 | 0.115 |
| Meta CLIP 2, combined | | 0.044 | 0.062 | 39.9 | 0.072 | 0.114 |
| Pic2Word | CLIP-L | 0.046 | 0.068 | 45.6 | 0.153 | 0.106 |
| LinCIR | CLIP-L | 0.110 | 0.135 | 23.5 | 0.141 | 0.152 |
| MagicLens-CLIP-B | ~0.15B | 0.111 | 0.128 | 15.8 | 0.159 | 0.152 |
| MMRet-CLIP-B (= BGE-VL-base) | **0.15B** | 0.153 | 0.173 | 12.7 | 0.123 | 0.176 |
| MagicLens-CLIP-L | ~0.4B | 0.155 | 0.178 | 14.4 | 0.151 | 0.182 |
| **MMRet-CLIP-L (= BGE-VL-large)** | **0.43B** | **0.178** | 0.197 | 10.9 | 0.120 | 0.188 |
| MMRet-MLLM-S2 | 7.57B | 0.203 | 0.239 | 18.0 | 0.151 | 0.149 |
| MMRet-MLLM-S1 | 7.57B | 0.224 | 0.238 | 6.4 | 0.091 | 0.162 |
| GPT-5 text proxy, post-merge | API | 0.236 | 0.255 | 7.9 | 0.094 | 0.180 |
| GPT-5 text proxy, pre-merge | API | 0.266 | 0.285 | 6.9 | 0.090 | 0.174 |
| Meta CLIP 2 combined + rerank | +7B | 0.087 | 0.089 | 2.7 | 0.039 | 0.149 |
| MMRet-CLIP-L + rerank | 0.43B + 7B | 0.236 | 0.244 | 3.5 | 0.074 | 0.208 |
| MagicLens-CLIP-L + rerank | +7B | 0.231 | 0.238 | 3.1 | 0.078 | 0.201 |
| GPT-5 pre-merge + rerank | | 0.272 | 0.281 | 3.5 | 0.062 | 0.193 |
| **MMRet-MLLM-S1 + rerank (best)** | 7.57B + 7B | **0.290** | 0.295 | 2.0 | 0.056 | 0.191 |

Notes on the table:
- The text proxy is GPT-5 writing short, medium and long target descriptions. Those are embedded with the Meta CLIP 2 text tower. "Pre-merge" averages the three text embeddings; "post-merge" fuses the scores.
- The re-ranker is **Qwen2.5-VL-7B**, pointwise. Its score is σ(ℓ_yes − ℓ_no) for "is the candidate relevant?". The authors measured ~120 ms per candidate with vLLM prefix caching ([§4.2.3, §4.3](https://arxiv.org/abs/2603.04598)).
- **Best ≤4B entries:** BGE-VL-large 0.178 (0.43B) and BGE-VL-base 0.153 (0.15B). Every model in the table that fits our budget is a CLIP-sized CIR model; the 7B re-ranker does not fit.

### 1.4 Baselines, released "licensed" version (repo [`metrics.csv`](https://github.com/pinterest/pinpoint-dataset/blob/main/metrics.csv), 7,635 queries; GPT rows 7,566)

| Model | P@1 | mAP@10 | mAP@10 noNeg | NegRecall@10 | R@50 |
|---|---|---|---|---|---|
| GPT-5 text pre-merge + rerank | 0.298 | **0.184** | 0.189 | 0.061 | 0.411 |
| GPT-5 text pre-merge | 0.288 | 0.179 | 0.190 | 0.089 | 0.411 |
| BGE-VL-MLLM-S1 + rerank | 0.296 | 0.170 | 0.174 | 0.057 | 0.345 |
| GPT-5 text post-merge | 0.264 | 0.158 | 0.168 | 0.093 | 0.388 |
| BGE-VL-MLLM-S1 | 0.233 | 0.131 | 0.141 | 0.087 | 0.345 |
| BGE-VL-MLLM-S2 | 0.193 | 0.121 | 0.141 | 0.122 | 0.339 |
| **BGE-VL-large (CLIP-L)** | 0.184 | **0.110** | 0.120 | 0.101 | 0.322 |
| Meta CLIP 2, combined | 0.092 | 0.076 | 0.103 | 0.141 | 0.277 |
| Meta CLIP 2, SLERP | 0.072 | 0.075 | 0.106 | 0.153 | 0.276 |
| Meta CLIP 2, text only | 0.112 | 0.064 | 0.068 | 0.066 | 0.218 |
| Meta CLIP 2, image only | 0.009 | 0.033 | 0.058 | 0.219 | 0.148 |

- The repo's re-ranker ([`rerank.py`](https://github.com/pinterest/pinpoint-dataset/blob/main/rerank.py)) defaults to Qwen2.5-VL-7B on the **top 20**. The prompt asks for a "PRECISE match showing the exact requested modification while preserving the reference image's key visual elements", answered "True or False". Score = P(True)/(P(True)+P(False)). The shared prefix is ordered so the KV cache can be reused across candidates.
- The repo does not explain why its numbers are lower than the paper's. The likely cause is the move to the licensed image subset. The ranking of methods is unchanged **[cause UNVERIFIED]**.

### 1.5 Findings that matter to us

- **Multi-image** ([§5.4, Table 4](https://arxiv.org/abs/2603.04598)): every model drops 48–72% (the abstract says 40–70%). Mean-pooling the two reference embeddings is the paper's baseline. Single vs. multi mAP@10 (paper version): MMRet-MLLM-S1 0.324 vs 0.067; MMRet-CLIP-L 0.262 vs 0.063; MagicLens-L 0.257 vs 0.062; GPT-5 + rerank 0.302 vs 0.074. **Re-ranking does not help multi-image queries** (§6.3); the identical before/after numbers in Table 4 suggest the re-ranker saw only one reference image **[my inference]**. On the released version, BGE-VL-large scores single 0.122 vs multi 0.027 (third-party reproduction, §2.2).
- **Negatives and precision trade-off** (§5.2, §6.1): CIR training raises mAP but also NegRecall. MMRet-MLLM-S1 is 3.4× Meta CLIP 2 on mAP with 25% more false positives. Text-only queries have the lowest NegRecall (0.018); image-only queries have the highest (0.164).
- **MLLM re-ranking** (§5.3, §6.2–6.3): it raises mAP@10 by 30–50% for every first stage. It also shrinks ΔmAP to 2–3.5% and cuts NegRecall roughly in half. Its cost is 10–30% *worse* paraphrase sensitivity, and it does not fix multi-image queries.
- **Paraphrase sensitivity rises with accuracy** (§5.5): strong models are 3–5× more sensitive than CLIP.
- **Training suggestions** (§7): multiple positives, explicit negatives, interleaved multi-image data, and linguistically diverse instructions. All baselines are zero-shot.

---

## 2. Everything that reports PinPoint numbers (as of 2026-12-12)

### 2.1 Search method

- **Citing works.** Semantic Scholar API ([citations endpoint](https://api.semanticscholar.org/graph/v1/paper/arXiv:2603.04598/citations?fields=title,externalIds,year,venue&limit=100)) and [OpenAlex](https://api.openalex.org/works?filter=cites:W7134076568) both list **4** citing works.
- **arXiv.** A full-text abstract search for "PinPoint" since 2026-03 found no other CIR paper.
- **GitHub.** Code search for `pinpoint_licensed.parquet` found the official repo plus 4 third-party repos. The official README's "Used by" section is empty, and there is no leaderboard.
- **Papers-with-Code** is defunct. The HF Papers page for 2603.04598 returned 404.

### 2.2 Results table

| Source | Type | Method | Params | PinPoint numbers | Code / weights | Fits ≤4B? |
|---|---|---|---|---|---|---|
| PinPoint paper and repo (above) | CVPR'26 | 20+ zero-shot baselines plus Qwen2.5-VL-7B re-ranking | | §1.3 and §1.4 | Code Apache-2.0, data CC BY 4.0; uses public HF weights | BGE-VL-base/large only |
| [patrick-hwang/CS419_cir_pinpoint](https://github.com/patrick-hwang/CS419_cir_pinpoint) (CS419 team) | Course repo, not peer-reviewed | Stage 1: MMRet-large (= BGE-VL-large), FAISS flat over 109,597 images. Stage 2: **Qwen3-VL-Reranker-2B** on the **top 50** at 336 px, KV-cached prompt prefix, `<img1>/<img2>` labels | 0.43 + 2.13 = 2.56B | **Full 7,635 q.** Stage 1 mAP@10 **0.1104** (matches the official baseline exactly; single 0.1216 / multi 0.0268), R@50 0.322. Re-ranked only: mAP@10 **0.1487**, mAP@10_noNeg 0.174, NegR@10 0.113. Fused (α=0.5, calibrated on CIRR val): mAP@1 0.233 / mAP@10 0.146. 905 of 1,356 queries with hits only in ranks 11–50 were moved into the top 10 | Code public (no licence file seen). Cached index on HF [`hdhphat2421/cs419-pinpoint`](https://huggingface.co/datasets/hdhphat2421/cs419-pinpoint) | Yes |
| same repo, [docs/H1_WEMM_RESULTS.md](https://github.com/patrick-hwang/CS419_cir_pinpoint/blob/main/docs/H1_WEMM_RESULTS.md) | | **tencent/WeMM-Embedding-2B**, zero-shot, native interleaved [img1, img2, text] input, Matryoshka | 2.72B | **Full 7,635 q, A100.** mAP@10 **0.1655** (2048-d), 0.1641 (1024-d), 0.1607 (512-d), 0.1574 (256-d). R@50 0.417 | Weights public, HF licence tag "other" naming Apache-2.0 ([card](https://huggingface.co/tencent/WeMM-Embedding-2B)); 2,720,809,792 params; report [arXiv 2608.24053](https://arxiv.org/abs/2608.24053) | Yes, alone |
| [AmnO-O/Improve-Pinpoint](https://github.com/AmnO-O/Improve-Pinpoint) (CS419 team), [RESULTS.md](https://github.com/AmnO-O/Improve-Pinpoint/blob/main/RESULTS.md) | Course repo | **Qwen3-VL-Embedding-2B** zero-shot, then a LoRA (r=16) trained on CIRR with InfoNCE plus 4 hard negatives, then **Qwen3-VL-Reranker-2B** on the top 20, z-score fusion α·z(s1)+(1−α)·z(logit s2) | 2.13B, or 4.26B with the re-ranker (they prune the re-ranker's vocabulary to get 3.98–3.995B) | **1,000 stratified queries on a 21.5K-image sub-gallery** (not comparable to the full 110K). Zero-shot mAP@10 0.226, NegR@10 0.172. + CIRR LoRA: 0.228, NegR@10 **0.114**, NegR@1 0.194 → 0.095. + re-ranker α=0.3: mAP@10 **0.263**, P@1 0.411. Single-image (871 q) vs 2-image (129 q): Hit@1 45.2% vs 13.2%. **2-image `<img1>:`/`<img2>:` labelling and top-50 depth: 2-image mAP@10 0.0864 → 0.0962 (+11% rel., all 1,006 2-image queries)**. Optimal α: 0.3 for 1-image, 0.0 for 2-image. Listwise LightOn-rerank-LW-0.8B was worse than Qwen3-VL-Reranker-2B (0.330 vs 0.371 on 200 q). Their BGE-VL-large stage-1 run (mAP@10 0.006) is clearly broken (official 0.110) | Code public. Weights: base models are public; adapters not checked | Borderline: 4.26B, or ~3.99B only via vocabulary pruning |
| [DerZ-apcs/composed-image-retrieval-CS419](https://github.com/DerZ-apcs/composed-image-retrieval-CS419) | Course repo | Combiner, BGE-VL fine-tuned, SigLIP2 / FG-CLIP2 | 1.77B | No PinPoint numbers (CIRR Codabench 0.679) | Public | Yes |
| TRIAD ([2611.12364](https://arxiv.org/abs/2611.12364)) | Benchmark | Cites PinPoint in related work only. Its own *constraints* track finds **negative-only queries score lower than positive-only ones in 16 of 17 configurations** at matched constraint counts (§5.2) | | None on PinPoint | | |
| FactEmbed ([2611.05193](https://arxiv.org/abs/2611.05193)) | CIR method (7B) | Cites PinPoint in related work only. Evaluates CIRR, CIRCO, FashionIQ | 7B | None | | No |
| CompoSET ([2610.41118](https://arxiv.org/abs/2610.41118)) | Compositionality benchmark | Related work only | | None | | |
| StaG-CoTMR ([IEEE CPNN 2026, doi:10.1109/CPNN71220.2026.11706452](https://ieeexplore.ieee.org/document/11706452/)) | ZS-CIR, paraphrase consistency | Abstract reports FashionIQ only. Full text not accessible **[UNVERIFIED whether it has PinPoint numbers]** | | Unknown | | |

Caveats on the third-party numbers:
- AmnO-O selected its LoRA adapter on a "200-query PinPoint dev" set (RESULTS.md, Phase 2). That breaks the rule we follow, so treat their LoRA gains as optimistic.
- Their sub-gallery of 21.5K images inflates absolute mAP compared with the 110K corpus.
- patrick-hwang's numbers use the full corpus and the official `evaluate.py`, and reproduce the official baseline exactly. They are the most comparable to ours.

### 2.3 What the numbers say, on one scale (released version, full corpus, mAP@10)

| System | Params | mAP@10 |
|---|---|---|
| BGE-VL-large | 0.43B | 0.110 |
| BGE-VL-MLLM-S1 | 7.57B | 0.131 |
| BGE-VL-large + Qwen3-VL-Reranker-2B (top-50) | 2.56B | 0.149 |
| WeMM-Embedding-2B | 2.72B | 0.166 |
| BGE-VL-MLLM-S1 + Qwen2.5-VL-7B rerank (top-20) | 14.6B | 0.170 |
| GPT-5 text proxy (+ rerank) | API | 0.179 (0.184) |

Qwen3-VL-Embedding-2B has no full-corpus number. On the 1,000-query subset it gets 0.226, which suggests it is at least on par with WeMM **[not directly comparable]**.

---

## 3. Lessons for our system, ranked by expected gain on PinPoint

Constraints: open weights only, ≤4B total parameters, PinPoint never used for training or tuning.

Our system: Qwen2-VL-2B (caption + yes/no re-rank), SigLIP2-so400m, a CIRR-trained Combiner, BGE-VL-large and BGE-VL-base fine-tuned on CIRR, and z-score fusion. CIRR val R@1 58.8; Codabench 0.7396. Gains below are **estimates** from the evidence cited, not measurements on our stack.

1. **Keep the MLLM yes/no re-ranker, make it deeper, and copy PinPoint's prompt.** Expected **+25–35% relative mAP@10**, plus a large cut in NegRecall.
   - Evidence: the paper (+30–50%); the official licensed run (0.131 → 0.170); the full-corpus 2B re-ranker (0.110 → 0.149).
   - Re-rank the **top 50**, not the top 20. BGE-VL-large's R@50 is 0.32 against R@10 0.16, and the 2B re-ranker moved 905 queries from ranks 11–50 into the top 10.
   - Use PinPoint's own wording: "precise match showing the exact requested modification while preserving key elements", True/False. Put the shared prefix (system, instruction, reference image) first so the KV cache can be reused.
   - Keep fusing with the stage-1 score rather than ranking by the re-ranker alone. α≈0.3–0.5 on the stage-1 z-score helped in both third-party repos. Our w=0.5 was tuned on CIRR, so do not push it further.
   - Cost: 7,635 × 50 pairs at our 178 ms/pair on an L4 is ~19 h. That needs prefix caching, lower `max_pixels` (336–448 px, as both teams used) or vLLM. An alternative is depth 30 for single-image queries and 50 for 2-image ones.
   - Swapping in **Qwen3-VL-Reranker-2B** (2.13B, purpose-trained, saves 0.08B over Qwen2-VL-2B) is worth testing on CIRR val. It would lose the caption branch unless it can still generate **[untested]**.

2. **Put the HyDE text-proxy branch first, and ensemble caption variants.**
   - Evidence: on both versions the best *first stage* is a generated target description embedded as text (GPT-5 pre-merge 0.179–0.266, above every CIR embedder). Averaging the text embeddings of short, medium and long descriptions ("pre-merge") beat score fusion ("post-merge") by 0.02–0.03. Text-only queries also had the lowest NegRecall.
   - Action: have Qwen2-VL-2B write 2–3 descriptions of different lengths (or sample several), average their SigLIP2 / BGE-VL text embeddings, and give the caption term more weight than CIRR suggested.
   - Our CIRR instruction weight of 3.25 exploits CIRR's "instruction leakage" ([paper §2.1](https://arxiv.org/abs/2603.04598)). PinPoint instructions are edits ("make it more rustic"), so the raw instruction alone is weak there: Meta CLIP 2 text-only gets 0.064.
   - Expected: moderate (+5–15% rel.) **[estimate]**. It may also reduce paraphrase sensitivity, because several captions average out the phrasing.

3. **Do not let the reference image or the CIRR-trained heads dominate the fusion.** Choose fusion weights on a non-CIRR dev set.
   - About 33% of queries are Context Fit and 4% Complement. In these the target is a *different object* that goes with the reference, so similarity to the reference image pulls in exactly the explicit negatives (image-only Meta CLIP 2 has NegRecall 0.22, the highest).
   - CIR-trained embedders gain mAP but retrieve more false positives (§5.2). Our Combiner and BGE-VL-ft were fine-tuned on CIRR, whose targets are near-copies of the reference.
   - Action: select the weights on a **FashionIQ val** or **CIRCO val** dev set, not CIRR val. Both are allowed and closer to PinPoint's products and multiple positives. Prefer weights that are good across CIRR, FashionIQ and CIRCO together over the CIRR optimum. Keep the zero-shot BGE-VL scores as fusion inputs next to the fine-tuned ones, because zero-shot training transfers better.
   - Expected: medium, but uncertain in sign per component **[estimate]**. This is the main risk of over-fitting to CIRR.

4. **A stronger first stage within budget: an interleaved MLLM embedder.**
   - On the full released corpus, WeMM-Embedding-2B (0.166) beats BGE-VL-large (0.110) by 50% relative and beats the 7.6B BGE-VL-MLLM. Qwen3-VL-Embedding-2B looks similar or better on a subset.
   - These models take **both reference images plus text in one prompt**, which mean-pooled CLIP-style models cannot do.
   - Budget: Qwen3-VL-Embedding-2B (2.13B) + Qwen2-VL-2B (2.21B) = 4.34B, which is over. It fits only if we drop Qwen2-VL and use Qwen3-VL-Embedding plus a ≤1.8B re-ranker/captioner (e.g. Qwen3.5-0.8B), or drop SigLIP2 and keep the Combiner on BGE-VL features. See `cir_landscape_2026.md` §4 #3–4.
   - Encoding 110K images with a 2B MLLM is slow: ~2.2 img/s on a T4 per AmnO-O, so ~14 h. Use an L4, a small `max_pixels`, and checkpointed shards.
   - Expected: large (+30–50% rel. on stage 1) **if** the budget swap does not cost us the re-ranker **[estimate]**.

5. **Treat multi-image (13.4%; 4× lower scores) explicitly.**
   - In the VLM prompts (caption and re-rank), pass both images, labelled `Image 1:` / `Image 2:` to match the `<img1>/<img2>` references in the instruction. That was worth +11% relative on 2-image queries for AmnO-O.
   - Rely more on the re-ranker for these queries (their best α was 0 for 2-image queries) and re-rank deeper (top 50).
   - For the embedding branches, use the caption written from both images, not a mean of the two image embeddings.
   - Expected overall gain is small. Even doubling the 2-image mAP (0.027 → 0.05) adds only ~+0.003 overall mAP@10, so this matters less than lessons 1–4.

6. **Negation and "must not" constraints (4.3% of queries, but they drive NegRecall).**
   - Embedding models handle negation poorly (TRIAD §5.2; CLIP-style text encoders).
   - Cheap fix in the style of SoFT ([2512.20781](https://arxiv.org/abs/2512.20781)): have the VLM extract a short "must-avoid" phrase when the instruction contains negation ("without", "no", "not", "remove"). Subtract λ·cos(candidate, must-avoid text) from the stage-1 score and state the constraint explicitly in the re-rank prompt. Do **not** put the negated word into the HyDE caption.
   - Choose λ on CIRR or FashionIQ queries that contain negation words.
   - Expected: small overall, but positive for NegRecall **[estimate]**.

7. **Engineering for the 110K corpus.**
   - Download the images once from the Pinterest CDN (109,597 of 109,600 were valid for the other team). Encode each gallery tower once and cache it in fp16. A flat matmul over 110K × d is fine on GPU (FAISS FlatIP in both repos).
   - SigLIP2 at our measured 35 ms/img is ~64 min. BGE-VL-large and base are well under that. Every extra gallery tower costs about an hour.
   - Submit 50 items per query: the scorer uses up to 50 (P@50, R@50, mAP@50).

**Not worth doing:**
- Listwise small re-rankers: LightOn-0.8B was slower and worse in AmnO-O's comparison.
- Fine-tuning the re-ranker on CIRR: it gave +1% in-domain and hurt PinPoint P@1 in AmnO-O's runs.
- Vocabulary pruning to sneak a 4.26B stack under 4B: it is legal arithmetic, but explain it if used.

---

## Sources

- PinPoint: https://arxiv.org/abs/2603.04598 · https://github.com/pinterest/pinpoint-dataset (README, `metrics.csv`, `rerank.py`, `evaluate.py`) · https://cvpr.thecvf.com/virtual/2026/poster/39850
- Citation indices: https://api.semanticscholar.org/graph/v1/paper/arXiv:2603.04598/citations · https://api.openalex.org/works?filter=cites:W7134076568
- Citing works: TRIAD https://arxiv.org/abs/2611.12364 · FactEmbed https://arxiv.org/abs/2611.05193 · CompoSET https://arxiv.org/abs/2610.41118 · StaG-CoTMR https://ieeexplore.ieee.org/document/11706452/
- Third-party PinPoint runs: https://github.com/patrick-hwang/CS419_cir_pinpoint · https://github.com/AmnO-O/Improve-Pinpoint · https://github.com/DerZ-apcs/composed-image-retrieval-CS419
- Models: https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B · https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B (arXiv 2601.04720) · https://huggingface.co/tencent/WeMM-Embedding-2B (arXiv 2608.24053) · https://huggingface.co/BAAI/BGE-VL-large
- SoFT: https://arxiv.org/abs/2512.20781
