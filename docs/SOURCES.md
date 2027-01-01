# Sources and bibliography

This is the bibliography of every model, dataset, method and tool the CS419 CIR project used or evaluated, for the final report. BibTeX entries are in [`references.bib`](references.bib); the keys are given in brackets below.

- **Gathered from:** `docs/EXPERIMENTS.md`, `docs/research/cir_landscape_2026.md`, `docs/research/pinpoint_papers.md`, and a grep of `scripts/*.py`, `cir/*.py` and `configs/` for HF ids and URLs.
- **Verification (2026-12-12):**
  - Paper titles, authors and years were checked against arXiv abstract pages.
  - Parameter counts and licences come from the HF API (`https://huggingface.co/api/models/<id>`: safetensors total and `license:` tag).
  - Repo licences come from the GitHub API.
- **[UNVERIFIED]** marks anything I could not confirm from a primary source.

## 1. Models

| Model | HF id | Params (safetensors) | Licence | Role in project | Paper | BibTeX key |
|---|---|---|---|---|---|---|
| Qwen2-VL-2B-Instruct | [`Qwen/Qwen2-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) | 2,208,985,600 | Apache-2.0 | **Used.** Target-caption generator (HyDE branch) and yes/no re-ranker | Wang et al., "Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution", arXiv [2409.12191](https://arxiv.org/abs/2409.12191), 2024 (tech report) | `wang2024qwen2vl` |
| Qwen3-VL-2B-Instruct | [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | 2,127,532,032 | Apache-2.0 | **Bake-off only.** Lost to Qwen2-VL-2B (R@1 16.4 vs 19.2 on 500 val queries) | Bai et al., "Qwen3-VL Technical Report", arXiv [2511.21631](https://arxiv.org/abs/2511.21631), 2025. The HF card itself lists the Qwen3 (2505.09388) and Qwen2.5-VL (2502.13923) reports | `bai2025qwen3vl` |
| SigLIP2 So400m/14 @384 | [`google/siglip2-so400m-patch14-384`](https://huggingface.co/google/siglip2-so400m-patch14-384) | 1,136,008,498 | Apache-2.0 | **Used.** Gallery and text encoder; features for the trained Combiner | Tschannen et al., "SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features", arXiv [2502.14786](https://arxiv.org/abs/2502.14786), 2025 | `tschannen2025siglip2` |
| BGE-VL-large (MMRet-L) | [`BAAI/BGE-VL-large`](https://huggingface.co/BAAI/BGE-VL-large) | 427,616,512 | MIT | **Used.** Zero-shot, then fine-tuned on CIRR train (`bge-vl-large-ft`) | Zhou et al., "MegaPairs: Massive Data Synthesis For Universal Multimodal Retrieval", ACL 2025 (Vol. 1, pp. 19076–19095), arXiv [2412.14475](https://arxiv.org/abs/2412.14475) | `zhou2025megapairs` |
| BGE-VL-base (MMRet-B) | [`BAAI/BGE-VL-base`](https://huggingface.co/BAAI/BGE-VL-base) | 149,620,736 | MIT | **Used.** Zero-shot, then fine-tuned on CIRR train (`bge-vl-base-ft`) | Same paper (MegaPairs) | `zhou2025megapairs` |
| GME-Qwen2-VL-2B | [`Alibaba-NLP/gme-Qwen2-VL-2B-Instruct`](https://huggingface.co/Alibaba-NLP/gme-Qwen2-VL-2B-Instruct) | 2,208,985,600 | Apache-2.0 | **Evaluated, rejected.** Over budget beside the VLM, and its training data includes CIRR | Zhang et al., "Bridging Modalities: Improving Universal Multimodal Retrieval by Multimodal Large Language Models", CVPR 2025, pp. 9274–9285; arXiv [2412.16855](https://arxiv.org/abs/2412.16855) (titled "GME: ...") | `zhang2025gme` |
| Qwen3-VL-Embedding-2B | [`Qwen/Qwen3-VL-Embedding-2B`](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B) | 2,127,532,032 | Apache-2.0 | **Evaluated** (`qwen3-vl-emb-2b` in `eval_retriever.py`): val R@1 57.0 on the first 300 queries, full gallery, no training. Probably saw CIRR train (MMEB-train) | Li et al., "Qwen3-VL-Embedding and Qwen3-VL-Reranker: A Unified Framework for State-of-the-Art Multimodal Retrieval and Ranking", arXiv [2601.04720](https://arxiv.org/abs/2601.04720), 2026 | `li2026qwen3vlembedding` |
| Qwen3-VL-Reranker-2B | [`Qwen/Qwen3-VL-Reranker-2B`](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B) | 2,127,532,032 | Apache-2.0 | **Candidate** re-ranker (see `pinpoint_papers.md`) | Same report as above | `li2026qwen3vlembedding` |
| SigLIP so400m (v1) | [`google/siglip-so400m-patch14-384`](https://huggingface.co/google/siglip-so400m-patch14-384) | 877,960,498 | Apache-2.0 | Config alternative only; not used in results | Zhai et al., "Sigmoid Loss for Language Image Pre-Training", ICCV 2023, arXiv 2303.15343 **[not re-checked]** | (none) |

Notes:
- **Budget of the final system:** 2.209 + 1.136 + 0.035 (Combiner) + 0.428 + 0.150 = **3.958B ≤ 4B** (`EXPERIMENTS.md` §10).
- **BGE-VL loading:** we load BGE-VL as a plain `CLIPModel` (identical weights), because its remote code fails on transformers 5.27.
- **GME loading:** we re-implemented GME on the built-in Qwen2-VL class.
- **Qwen3-VL-Embedding loading:** built-in `Qwen3VLForConditionalGeneration` (no remote code), re-implementing the card's `scripts/qwen3_vl_embedding.py` (chat prompt, last-token pooling). The query instruction is the one the official MMEB-V2 eval uses for CIRR. Code: [github.com/QwenLM/Qwen3-VL-Embedding](https://github.com/QwenLM/Qwen3-VL-Embedding).

## 2. Datasets

| Dataset | What we used | Source we downloaded from | Licence | Paper | BibTeX key |
|---|---|---|---|---|---|
| **CIRR** | Train: 28,225 triplets (Combiner, BGE-VL fine-tuning). Val: 4,181 queries / 2,297 images (Codabench public split and local eval). Official captions `cap.rc2.{split}.json` | Codabench `cirr-public-data.zip` (course). Annotations from [github.com/Cuberick-Orion/CIRR](https://github.com/Cuberick-Orion/CIRR) (branch `cirr_dataset`, MIT). **Val images:** HF [`royokong/cirr_imgs`](https://huggingface.co/datasets/royokong/cirr_imgs) (parquet; no licence tag) | Repo MIT; images follow NLVR2 terms | Liu et al., "Image Retrieval on Real-life Images with Pre-trained Vision-and-Language Models", ICCV 2021, arXiv [2108.04024](https://arxiv.org/abs/2108.04024) | `liu2021cirr` |
| **NLVR2** (image source of CIRR) | 16,939 CIRR **train** images | HF [`pingzhili/nlvr2`](https://huggingface.co/datasets/pingzhili/nlvr2) (parquet of the original NLVR2 images; no licence tag). An earlier attempt with [`clides/M-BEIR-CIRR-Images`](https://huggingface.co/datasets/clides/M-BEIR-CIRR-Images) hit HF 429 rate limits | NLVR2 images are web photos for research use **[licence terms not re-checked]** | Suhr et al., "A Corpus for Reasoning About Natural Language Grounded in Photographs", ACL 2019, arXiv [1811.00491](https://arxiv.org/abs/1811.00491) | `suhr2019nlvr2` |
| M-BEIR (tried mirror only) | none in final results | see above | | Wei et al., "UniIR: Training and Benchmarking Universal Multimodal Information Retrievers", arXiv [2311.17136](https://arxiv.org/abs/2311.17136) (ECCV 2024 **[venue not re-checked]**) | `wei2024uniir` |
| **FashionIQ** | 17,977 train triplets (dedup) / 25,136 images, extra Combiner data | HF mirror [`NeuralSurvivor/FashionIQAndShoe`](https://huggingface.co/datasets/NeuralSurvivor/FashionIQAndShoe) (zip, 658 MB; no licence tag, so mirror provenance is **[UNVERIFIED]**) | Annotations CDLA (per `EXPERIMENTS.md` §11 **[not re-checked]**); Amazon product images, research use | Wu et al., "Fashion IQ: A New Dataset Towards Retrieving Images by Natural Language Feedback", CVPR 2021, arXiv [1905.12794](https://arxiv.org/abs/1905.12794) | `wu2021fashioniq` |
| **LaSCo** | 359,077 train triplets / 81,652 images, extra Combiner data | [github.com/levymsn/LaSCo](https://github.com/levymsn/LaSCo) (`downloads/lasco_train.json`, MIT) plus COCO train2014 images from `http://images.cocodataset.org/` (13.5 GB zip) | Repo MIT; COCO images under COCO/Flickr terms | Levy et al., "Data Roaming and Quality Assessment for Composed Image Retrieval", AAAI 2024, 38(4):2991–2999, arXiv [2303.09429](https://arxiv.org/abs/2303.09429) | `levy2024lasco` |
| **COCO** (LaSCo images) | train2014 images | cocodataset.org | CC BY 4.0 annotations; Flickr image terms **[not re-checked]** | Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014, arXiv [1405.0312](https://arxiv.org/abs/1405.0312) | `lin2014coco` |
| **UltraEdit** | Partially fetched: first ~100K triplets passing the edit filter (~69% pass rate) | HF [`BleachNick/UltraEdit_500k`](https://huggingface.co/datasets/BleachNick/UltraEdit_500k) | CC-BY-4.0 (HF tag) | Zhao et al., "UltraEdit: Instruction-based Fine-Grained Image Editing at Scale", NeurIPS 2024 Datasets & Benchmarks, arXiv [2407.05282](https://arxiv.org/abs/2407.05282) | `zhao2024ultraedit` |
| **MegaPairs** | **Not used yet.** The fetch code supports the ungated repack | Original [`JUNJIE99/MegaPairs`](https://huggingface.co/datasets/JUNJIE99/MegaPairs) (**gated: auto**, CC-BY-4.0 tag). Repack [`86Cao/MegaPairs-Standard`](https://huggingface.co/datasets/86Cao/MegaPairs-Standard), whose HF tag says Apache-2.0, which conflicts with the original's CC-BY-4.0. Third-party, so treat the original terms as binding | CC-BY-4.0 (original) | Zhou et al., ACL 2025, arXiv [2412.14475](https://arxiv.org/abs/2412.14475) | `zhou2025megapairs` |
| **PinPoint** | **Evaluation only (private test).** Never used for training, tuning or model selection. We read only the paper, README and published baseline metrics | [github.com/pinterest/pinpoint-dataset](https://github.com/pinterest/pinpoint-dataset) | Code Apache-2.0; data CC BY 4.0; images CC BY 2.0 per `image_attribution.json` | Mahadev et al., "PinPoint: Evaluation of Composed Image Retrieval with Explicit Negatives, Multi-Image Queries, and Paraphrase Testing", CVPR 2026, pp. 9742–9751, arXiv [2603.04598](https://arxiv.org/abs/2603.04598) | `mahadev2026pinpoint` |

## 3. Methods we built on

| Idea | Where we use it | Primary source(s) | BibTeX key |
|---|---|---|---|
| **HyDE**: generate a hypothetical document (the target caption), then retrieve with it | VLM writes a description of the *target* image; SigLIP2 / BGE-VL text towers embed it | Gao, Ma, Lin, Callan, "Precise Zero-Shot Dense Retrieval without Relevance Labels", ACL 2023, arXiv [2212.10496](https://arxiv.org/abs/2212.10496) | `gao2023hyde` |
| **CIReVL**: training-free CIR by recomposing a caption in language | Same caption branch. Our VLM sees the image directly instead of a captioner followed by an LLM | Karthik, Roth, Mancini, Akata, "Vision-by-Language for Training-Free Compositional Image Retrieval", ICLR 2024, arXiv [2310.09291](https://arxiv.org/abs/2310.09291) | `karthik2024cirevl` |
| **CLIP4Cir Combiner**: a learned fusion of frozen image and text features | `cir/combiner.py`, 34.6M params on frozen SigLIP2 features | Baldrati, Bertini, Uricchio, Del Bimbo, "Composed Image Retrieval using Contrastive Learning and Task-oriented CLIP-based Features", ACM TOMM 2023, arXiv [2308.11485](https://arxiv.org/abs/2308.11485). Also "Effective Conditioned and Composed Image Retrieval Combining CLIP-Based Features", CVPR 2022 (demo) pp. 21466–21474. Code: [github.com/ABaldrati/CLIP4Cir](https://github.com/ABaldrati/CLIP4Cir) (MIT) | `baldrati2023clip4cir`, `baldrati2022clip4cir` |
| **MLLM yes/no (true/false) re-ranking**: score = token-logit difference | `cir/rerank.py`: Qwen2-VL-2B on the fused top 20, score blended with weight 0.5 | Token-logit relevance: Nogueira, Jiang, Lin, "Document Ranking with a Pretrained Sequence-to-Sequence Model", Findings of EMNLP 2020, arXiv [2003.06713](https://arxiv.org/abs/2003.06713). Zero-shot MLLM re-ranking of composed queries: Lin et al., "MM-Embed", ICLR 2025, arXiv [2411.02571](https://arxiv.org/abs/2411.02571). Applied to CIR with σ(ℓ_yes−ℓ_no) on Qwen2.5-VL-7B: PinPoint §4.2.3, arXiv [2603.04598](https://arxiv.org/abs/2603.04598) | `nogueira2020monot5`, `lin2025mmembed`, `mahadev2026pinpoint` |
| **z-score late fusion**: per-query standardise each source's scores, then take a weighted sum | `scripts/fuse_extra.py`, `scripts/write_fused.py` | Montague & Aslam, "Relevance Score Normalization for Metasearch", CIKM 2001 (not on arXiv; **[UNVERIFIED]** pages). Fox & Shaw, "Combination of Multiple Searches" (CombSUM), TREC-2, 1994 (**[UNVERIFIED]**) | `montague2001zscore`, `fox1994combsum` |
| **InfoNCE** contrastive loss over the full gallery | Combiner training and BGE-VL fine-tuning | van den Oord, Li, Vinyals, "Representation Learning with Contrastive Predictive Coding", arXiv [1807.03748](https://arxiv.org/abs/1807.03748), 2018. Symmetric image–text form: Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (CLIP), ICML 2021, arXiv [2103.00020](https://arxiv.org/abs/2103.00020) | `oord2018cpc`, `radford2021clip` |
| **LoRA** (low-rank adapters) | Query-side fine-tune of Qwen3-VL-Embedding-2B (`scripts/finetune_qwen3emb.py`: r=16, alpha=32, dropout 0.05 on the LLM attention + MLP projections, 17,432,576 params; frozen base-model gallery) | Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", arXiv [2106.09685](https://arxiv.org/abs/2106.09685), 2021 (ICLR 2022) | `hu2021lora` |
| **Must-avoid soft filtering** (proposed, not yet built) | PinPoint negation queries | Jung et al., "Soft Filtering: Guiding Zero-shot Composed Image Retrieval with Prescriptive and Proscriptive Constraints", arXiv [2512.20781](https://arxiv.org/abs/2512.20781), 2025 | `jung2025soft` |

Added for the report (2026-12-24):

| Idea | Where we use it | Source | BibTeX key |
|---|---|---|---|
| **Relevance feedback** | `demo/engine.py`, `scripts/eval_feedback.py` (moved from query vectors to scores) | Rocchio, in Salton (ed.), The SMART Retrieval System, 1971 | `rocchio1971` |
| **Simulated-user evaluation of interactive image retrieval** | `scripts/eval_feedback.py` | Guo et al., NeurIPS 2018, arXiv [1805.00145](https://arxiv.org/abs/1805.00145) | `guo2018dialog` |
| **Cascade ranking** | `scripts/eval_cascade.py` (background) | Wang, Lin, Metzler, SIGIR 2011, doi [10.1145/2009916.2009934](https://doi.org/10.1145/2009916.2009934) | `wang2011cascade` |
| **TIRG** (origin of the task) | Background | Vo et al., CVPR 2019, doi [10.1109/CVPR.2019.00660](https://doi.org/10.1109/CVPR.2019.00660) | `vo2019tirg` |
| **CIR survey** | Background | Song et al., ACM TOIS 2025, doi [10.1145/3767328](https://doi.org/10.1145/3767328) | `song2025survey` |
| **Vocabulary pruning of Qwen3-VL-Reranker-2B** | Prior work for `cir/vocab_prune.py` | [AmnO-O/Improve-Pinpoint](https://github.com/AmnO-O/Improve-Pinpoint), RESULTS.md Phase 5 (2026-12-09) | footnote in the report (`amno2026improve` in the .bib) |
| **PinPoint v2.0 release notes** | Limitations section; README only, no label file opened | [pinterest/pinpoint-dataset](https://github.com/pinterest/pinpoint-dataset) (read 2026-12-31) | `pinpoint2026v2` |
| **Evidence for the s03 re-ranker** | Choice of s03 | Course repositories [patrick-hwang/CS419_cir_pinpoint](https://github.com/patrick-hwang/CS419_cir_pinpoint), [AmnO-O/Improve-Pinpoint](https://github.com/AmnO-O/Improve-Pinpoint) | footnotes in the report (`hwang2026pinpoint`, `amno2026improve` in the .bib) |

Further CIR papers are discussed in the research notes but not built on. Their links are in `docs/research/cir_landscape_2026.md` (Sources) and `docs/research/pinpoint_papers.md`. Add BibTeX entries for any of them that the report cites.

## 4. Tools and compute

| Tool | Version / detail | Citation | BibTeX key |
|---|---|---|---|
| PyTorch | 2.14 + CUDA 13.0 on Colab (`requirements.txt`: torch ≥ 2.6) | Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library", NeurIPS 2019, arXiv [1912.01703](https://arxiv.org/abs/1912.01703) | `paszke2019pytorch` |
| Hugging Face Transformers | 5.27 on Colab (`requirements.txt`: ≥ 4.57). Also `accelerate`, `huggingface_hub`, `qwen-vl-utils` | Wolf et al., "Transformers: State-of-the-Art Natural Language Processing", EMNLP 2020 System Demonstrations, arXiv [1910.03771](https://arxiv.org/abs/1910.03771) | `wolf2020transformers` |
| Hugging Face PEFT | 0.22 (`requirements.txt`: peft). LoRA injection, adapter save/load, and `disable_adapter()` for base-model gallery embeddings | Mangrulkar et al., "PEFT: State-of-the-art Parameter-Efficient Fine-Tuning methods", 2022, https://github.com/huggingface/peft (software, no paper) | `peft2022` |
| Other Python libraries | numpy, pandas, pyarrow, Pillow, tqdm, PyYAML, sentencepiece, protobuf, pytest (`requirements.txt`) | Cite as software if needed | (none) |
| Google Colab Pro | NVIDIA L4 (23 GB) for indexing, captioning, re-ranking and fine-tuning. Local development on an RTX 5060 Laptop (8 GB) | https://colab.research.google.com/ (no paper) | (none) |
| Codabench | Course competition hosting the CIRR public phase and the PinPoint private test. Our best public score was 0.73955 (2nd) | Platform: Xu et al., Patterns 2022, arXiv [2110.05802](https://arxiv.org/abs/2110.05802); public instance https://www.codabench.org/. Competition: https://www.codabench.org/competitions/18798/ (phase 31741 "Training - Public Test") | `xu2022codabench` |
| ElevenLabs | AI voice for the demo video narration only (`eleven_multilingual_v2`); not used in the retrieval pipeline. Free-plan output needs attribution to elevenlabs.io | https://elevenlabs.io/docs/api-reference/text-to-speech/convert | (none) |
| Course brief | `docs/CS419-Project-Description.pdf`: ≤4B total params, no proprietary APIs, PinPoint as private test | (course document) | (none) |

## 5. Items I could not verify

- **CVPR 2026 page numbers for PinPoint (9742–9751)** come from another paper's bibliography; the CVF site returned 403. A search snippet gives 7,846 queries for the CVPR abstract against 7,635 on arXiv.
- **Venues re-stated from memory, not opened this session:** COCO (ECCV 2014), HyDE (ACL 2023), CIReVL (ICLR 2024), monoT5 (Findings of EMNLP 2020), UniIR (ECCV 2024), Transformers (EMNLP 2020 demos, pp. 38–45), Codabench (Patterns 3(7), 2022; journal title and author order).
- **Montague & Aslam 2001 and Fox & Shaw 1994** are not on arXiv; their metadata was not checked.
- **Licences of the HF mirrors** `royokong/cirr_imgs`, `pingzhili/nlvr2`, `NeuralSurvivor/FashionIQAndShoe` and `clides/M-BEIR-CIRR-Images`: none have a licence tag. Their provenance is third-party.
- **Licence conflict on the MegaPairs repack:** `86Cao/MegaPairs-Standard` is tagged Apache-2.0, while the original `JUNJIE99/MegaPairs` is CC-BY-4.0.
- **FashionIQ annotation licence (CDLA)** and the NLVR2 image terms were not re-checked.
