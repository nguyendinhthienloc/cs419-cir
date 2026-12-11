I am starting the read-only review by reading the core documentation, configuration, and data loader files, inspecting the CSV headers/samples, and checking the Hugging Face model cards for parameter counts and licenses.
I have read the documentation, config, and data loader, and checked initial model info. Next, I am verifying the exact safetensors parameter counts on Hugging Face and checking the CSV files for edge cases (row counts, multi-reference rows, encodings, whitespace, or duplicates).
I am now cross-checking `data/cirr_official/cap.rc2.val.json` and the local parquet metadata against `cir/data.py`, and looking up exact parameter counts for the three Hugging Face models plus details on the PinPoint benchmark.
I am running a quick read-only check on the local parquet schema and verifying exact SigLIP2-SO400M parameter counts on Hugging Face.
I have completed the code, CSV, parquet, and model-card verification. Before writing the final review, I am checking one candidate CIR-specialized encoder (`BAAI/bge-vl-large`) to ensure my improvement recommendations stay strictly within the 4B parameter and open-license constraints.
Here is the read-only review of the project. No files were modified.

*(CSV sanity check: `public-inputs` has 2,297 images and 4,181 queries matching `cap.rc2.val.json` 1:1 with 0 missing targets/refs and 0 populated `reference_image_id_2`; `train-data` has 16,939 images and 28,225 queries/GT rows, 1 positive/query, no UTF-8 BOM.)*

---

### 1. Bugs & Edge Cases in `cir/data.py` (Ranked by Severity)

- **[Critical] Parquet loading will OOM on large corpora & breaks on non-CIRR ID prefixes** — [cir/data.py:94-108](file:///D:/CIR/cir/data.py#L94-L108), [cir/data.py:18](file:///D:/CIR/cir/data.py#L18)
  - `pq.read_table(f, ...).to_pylist()` ([cir/data.py:102](file:///D:/CIR/cir/data.py#L102)) materializes an entire shard as Python dicts on top of the Arrow table (~2–3× peak RAM), stores **every** row in `blobs` without filtering to `set(wanted)` ([cir/data.py:103-104](file:///D:/CIR/cir/data.py#L103-L104)), and holds all image bytes permanently in RAM. On PinPoint (110K images, ~6–15 GB encoded bytes) or CIRR train+val, this will OOM a 12.7 GB Colab CPU runtime before models even load. Stream row-groups (`pq.ParquetFile.iter_batches`) for indexing, or use a disk-backed/LRU store.
  - `blobs[IMG_PREFIX + row[id_col]]` ([cir/data.py:104](file:///D:/CIR/cir/data.py#L104)) unconditionally prepends `"cirr:img:"`. Any parquet whose IDs already carry a prefix or belong to PinPoint will immediately throw `KeyError` at [cir/data.py:107](file:///D:/CIR/cir/data.py#L107).
  - `row[img_col]["bytes"]` ([cir/data.py:104](file:///D:/CIR/cir/data.py#L104)) crashes if a parquet stores raw `bytes` directly or `{"bytes": None, "path": ...}`.
- **[High] File descriptor leak in `ImageStore.from_folder` (and unclosed JSON handle)** — [cir/data.py:84-91](file:///D:/CIR/cir/data.py#L84-L91), [cir/data.py:63](file:///D:/CIR/cir/data.py#L63)
  - `ImageStore.get` ([cir/data.py:85](file:///D:/CIR/cir/data.py#L85)) calls `self._loader(image_id).convert("RGB")` without closing the `PIL.Image` opened by `Image.open(root / index[i])` ([cir/data.py:91](file:///D:/CIR/cir/data.py#L91)). Iterating over 110K images on Linux/Colab can hit `OSError: Too many open files` (`ulimit -n` = 1024). Wrap `Image.open(...)` in a `with` block and `.convert("RGB")` inside it.
  - `json.load(open(path, encoding="utf-8"))` ([cir/data.py:63](file:///D:/CIR/cir/data.py#L63)) also lacks a `with` context manager.
- **[High] Fragile multi-reference parsing in `load_queries`** — [cir/data.py:34-41](file:///D:/CIR/cir/data.py#L34-L41)
  - Hardcodes only `reference_image_id` and `reference_image_id_2` ([cir/data.py:37-39](file:///D:/CIR/cir/data.py#L37-L39)). If PinPoint provides `>2` reference columns (`reference_image_id_3`, …) or a delimiter/JSON list in one column, extra references are silently dropped.
  - `if r.get("reference_image_id_2"):` ([cir/data.py:38](file:///D:/CIR/cir/data.py#L38)) is truthy for whitespace (`" "`) or sentinel strings (`"nan"`, `"None"`), and neither ref ID is `.strip()`ped—producing invalid IDs that fail downstream in `ImageStore.get`.
- **[Medium] CSV parsing edge cases & silent deduplication/duplicates** — [cir/data.py:29-31](file:///D:/CIR/cir/data.py#L29-L31), [cir/data.py:49-54](file:///D:/CIR/cir/data.py#L49-L54), [cir/data.py:90](file:///D:/CIR/cir/data.py#L90)
  - `_read_csv` ([cir/data.py:30](file:///D:/CIR/cir/data.py#L30)) uses `encoding="utf-8"` instead of `"utf-8-sig"`. A UTF-8 BOM in private test CSVs turns the first header into `"\ufeffinput_id"` / `"\ufeffimage_id"` and causes an immediate `KeyError`. It also does not guard against trailing blank lines or malformed rows (`None` key/values from `csv.DictReader`).
  - `load_gt` ([cir/data.py:49-54](file:///D:/CIR/cir/data.py#L49-L54)) does not deduplicate `(query_index, retrieved_image_id)`, which would inflate `|pos|` in `map_at_k`. Conversely, `dict(load_image_index(images_csv))` ([cir/data.py:90](file:///D:/CIR/cir/data.py#L90)) silently overwrites duplicate `image_id` rows; also `root / index[i]` ([cir/data.py:91](file:///D:/CIR/cir/data.py#L91)) silently ignores `root` if `location` starts with `/`.
- **[Low] Official CIRR JSON mapping subtleties & empty `CIR_ROOT`** — [cir/data.py:57-71](file:///D:/CIR/cir/data.py#L57-L71), [cir/config.py:11](file:///D:/CIR/cir/config.py#L11)
  - `load_cirr_official` ([cir/data.py:57-71](file:///D:/CIR/cir/data.py#L57-L71)) hardcodes `IMG_PREFIX` ([cir/data.py:68-69](file:///D:/CIR/cir/data.py#L68-L69)) and defaults `split_prefix = VAL_Q_PREFIX` (easy to mis-prefix `train`/`test1`). On `cap.rc2.test1.json`, `target_hard` is absent so `gt` returns `{}` silently; on `val`, `target_soft` (secondary positives) is discarded.
  - `ROOT = Path(os.environ.get("CIR_ROOT", REPO))` ([cir/config.py:11](file:///D:/CIR/cir/config.py#L11)) evaluates to `Path(".")` (CWD) rather than `REPO` if `CIR_ROOT=""` is exported empty; use `os.environ.get("CIR_ROOT") or REPO`.

---

### 2. Architecture & Contract Risks (CIRR & Private PinPoint Test) (Ranked by Severity)

- **[Critical] `rerank.top_k: 20` vs `output.k: 50` caps Recall@25/50 and hurts PinPoint mAP@K** — [configs/default.yaml:18-22](file:///D:/CIR/configs/default.yaml#L18-L22), [docs/ARCHITECTURE.md:80-84](file:///D:/CIR/docs/ARCHITECTURE.md#L80-L84)
  - Reranking only top-20 leaves ranks 21–50 untouched, so Recall@25 and Recall@50 get **zero benefit** from reranking. On PinPoint (~9.1 positives/query in a 110K corpus), true positives frequently land at ranks 21–100 after Stage 1; none can be promoted into top-20 or top-50.
  - `combine(stage1, rerank, weight)` ([docs/ARCHITECTURE.md:84](file:///D:/CIR/docs/ARCHITECTURE.md#L84)) z-normalizes each row over only 20 candidates: (a) if all 20 logits collapse (`std == 0`), it produces `NaN`; (b) those z-scores cannot be cleanly merged with un-reranked ranks 21–50 without explicit rank splicing.
- **[Critical] `fuse_scores` dense `[Q, N]` matrix will OOM on PinPoint (110K corpus)** — [docs/ARCHITECTURE.md:56-62](file:///D:/CIR/docs/ARCHITECTURE.md#L56-L62)
  - Returning a full float32 `[Q, N]` array on PinPoint (~7.6K queries × 110K images) is ~3.36 GB per matrix; computing `text_sim`, `ref_sim`, and fused sum simultaneously peaks at **~10–13.5 GB RAM** before `topk` sorting/partitioning. `fuse_scores`/`topk` should process queries in chunks (e.g., 256–512 queries at a time) or via FAISS/chunked GPU matmul.
- **[Critical] Metric bug: `recall_at_k` defined as Hit@K instead of multi-positive Recall@K** — [docs/ARCHITECTURE.md:90-91](file:///D:/CIR/docs/ARCHITECTURE.md#L90-L91)
  - `recall_at_k` is spec'd as `# hit if any positive in top-k` ([docs/ARCHITECTURE.md:90](file:///D:/CIR/docs/ARCHITECTURE.md#L90)). That equals Recall@K on CIRR (1 positive), but diverges sharply from standard IR Recall@K (`|top_k ∩ pos| / |pos|`) on PinPoint (~9 positives/query). Local ablations won't reflect multi-positive recall unless both standard Recall@K and Hit@K are tracked (also confirm Codabench's exact `AP@k` denominator and submission CSV schema, still marked unknown in [README.md:36](file:///D:/CIR/README.md#L36)).
- **[High] Multi-image queries & reference-image fusion fail on PinPoint** — [docs/ARCHITECTURE.md:57-61](file:///D:/CIR/docs/ARCHITECTURE.md#L57-L61), [configs/default.yaml:14](file:///D:/CIR/configs/default.yaml#L14)
  - Mean-pooling two reference embeddings (`ref_emb`, [docs/ARCHITECTURE.md:57](file:///D:/CIR/docs/ARCHITECTURE.md#L57)) blends distinct objects/attributes into an incoherent midpoint (PinPoint reports 40–70% drops on multi-image queries) and shrinks vector norm (up to $1/\sqrt{2}$) if not re-normalized, silently down-weighting `image_weight` on 2-ref queries.
  - Tuning `image_weight` solely on CIRR val ([configs/default.yaml:14](file:///D:/CIR/configs/default.yaml#L14), [docs/ARCHITECTURE.md:108](file:///D:/CIR/docs/ARCHITECTURE.md#L108)) will overfit it too high: CIRR targets share tight NLVR2 visual subsets with references, whereas PinPoint injects visually similar **hard negatives** that closely match the reference image and will be pulled to top ranks by high `image_weight`.
  - `mask_references` ([docs/ARCHITECTURE.md:61](file:///D:/CIR/docs/ARCHITECTURE.md#L61)) unconditionally enforces the CIRR self-masking rule with no config toggle in [configs/default.yaml](file:///D:/CIR/configs/default.yaml), and doesn't guard against near-duplicate references in a 110K corpus.
- **[High] Pointwise VLM `Yes/No` reranker: latency, hard-negative bias, and token fragility** — [docs/ARCHITECTURE.md:80-84](file:///D:/CIR/docs/ARCHITECTURE.md#L80-L84), [configs/default.yaml:8,16-20](file:///D:/CIR/configs/default.yaml#L8-L20)
  - **Throughput/efficiency** (part of the 60% system grade, [README.md:19](file:///D:/CIR/README.md#L19)): On a 2-ref query + 1 candidate at `max_pixels: 401408` (512 visual tokens/image), each forward pass processes ~1,536 visual tokens. Scaling to PinPoint (~7.6K queries × 20–50 candidates = 152K–380K passes) takes hours on a single Colab GPU.
  - **Bias & tokenization**: Small 2B VLMs exhibit strong `"Yes"` bias on visually similar PinPoint hard negatives, and `"Yes"`/`" Yes"`/`"yes"` are distinct BPE tokens in Qwen—scoring a single token ID without verifying chat-template prefix and marginalizing case/leading-space variants is error-prone.
- **[High] Single greedy HyDE caption + SigLIP2 64-token & lowercasing gotchas** — [docs/ARCHITECTURE.md:52,71,75-76](file:///D:/CIR/docs/ARCHITECTURE.md#L52), [configs/default.yaml:6](file:///D:/CIR/configs/default.yaml#L6)
  - A single greedy caption loses unmentioned reference context (background, breed, pose), over-specifies incidental details (hurting recall across PinPoint's ~9 diverse positives), and amplifies sensitivity to PinPoint's 6 instruction paraphrases and typos (e.g., `"mae the human..."` in `public-inputs/queries.csv`).
  - `max_new_tokens: 64` ([configs/default.yaml:6](file:///D:/CIR/configs/default.yaml#L6)) counts Qwen tokens, which can exceed SigLIP2's `max_length=64` Gemma SentencePiece limit ([docs/ARCHITECTURE.md:52](file:///D:/CIR/docs/ARCHITECTURE.md#L52)), silently truncating the tail of the caption.
  - **SigLIP2 lowercasing & FP16**: `google/siglip2-so400m-patch14-384` was trained with **lowercased** text; verify the processor lowercases mixed-case VLM captions. Also `SigLIPEncoder` defaults to `dtype=torch.float16` ([docs/ARCHITECTURE.md:43](file:///D:/CIR/docs/ARCHITECTURE.md#L43)), whereas SigLIP2 weights are FP32 and can suffer minor precision/overflow drift in FP16 compared to `bfloat16` (on L4/A100) or `float32`.
- **[Low] Contract/config naming mismatch** — [docs/ARCHITECTURE.md:60](file:///D:/CIR/docs/ARCHITECTURE.md#L60) vs [configs/default.yaml:15](file:///D:/CIR/configs/default.yaml#L15)
  - `fuse_scores` takes `instr_weight`, while YAML defines `fusion.instruction_weight`. Also `querygen.py` ([docs/ARCHITECTURE.md:75-76](file:///D:/CIR/docs/ARCHITECTURE.md#L75-L76)) should explicitly require tagging multi-image prompts as `"Image 1"` / `"Image 2"` so positional references bind correctly.

---

### 3. Parameter Cap (≤ 4B) & License Verification

All three models are **open-weight** under **Apache-2.0**, which explicitly permits academic, research, and commercial use:

| Model (Hugging Face) | Verified Parameters | License | Notes |
|---|---:|---|---|
| `Qwen/Qwen3-VL-2B-Instruct` | **~2.13B** (~1.72B LM + 407M ViT) | Apache-2.0 | `tie_word_embeddings: true` |
| `Qwen/Qwen2-VL-2B-Instruct` | **~2.21B** (2,208,985,600) | Apache-2.0 | `tie_word_embeddings: true` |
| `google/siglip2-so400m-patch14-384` | **~1.14B** (~428M ViT + ~708M text, incl. 256k×1152 = 295M Gemma vocab) | Apache-2.0 | HF card rounds to "1B"; FP32 safetensors ≈ 4.54 GB |

- **Totals**:
  - `Qwen3-VL-2B` + `SigLIP2-SO400M` ≈ **3.27B ≤ 4.0B** (~0.73B headroom; matches [docs/ARCHITECTURE.md:19](file:///D:/CIR/docs/ARCHITECTURE.md#L19)).
  - `Qwen2-VL-2B` + `SigLIP2-SO400M` ≈ **3.35B ≤ 4.0B** (~0.65B headroom).
- **Important guardrails**:
  1. Reuse **one** VLM for both `querygen` and `rerank`—never ensemble Qwen2-VL + Qwen3-VL (5.48B > 4B).
  2. Both Qwen models tie `embed_tokens` and `lm_head`; PyTorch's `sum(p.numel() for p in m.parameters())` deduplicates tied parameters (matching safetensors). Even under a strict double-counting audit (+0.23B–0.31B), both stacks remain ~3.58B ≤ 4.0B.

---

### 4. Top 3 Concrete Ideas to Improve Accuracy (≤ 4B Cap, No PinPoint Training)

1. **Add `BAAI/BGE-VL-large` (~428M, MIT license) as a Native CIR Dual-Retriever Ensemble (+0.43B → ~3.70B total ≤ 4B)**
   - **Why it helps**: `BGE-VL-large` is open-weight (MIT), trained on public MegaPairs (no PinPoint data; declare in report per [README.md:8](file:///D:/CIR/README.md#L8)), and natively embeds `(reference_image, instruction)` directly in CLIP-L space—preserving fine-grained visual details (textures, breeds, framing) that HyDE captions drop.
   - **How**: Index the corpus with both `SigLIP2-SO400M` and `BGE-VL-large` (offline, fast), then combine Stage-1 rankings via **Reciprocal Rank Fusion (RRF)** or tuned z-score fusion. You still stay comfortably under 4B (`2.13B + 1.14B + 0.43B = 3.70B`). *(Alternative if you want a trained component with 0 extra params: LoRA-fine-tune and merge `Qwen3-VL-2B` as a VLM2Vec-style composed retriever strictly on CIRR train + public CIR datasets like FashionIQ/CIRCO.)*
2. **Multi-Hypothesis + Negation-Aware HyDE with Explicit Multi-Image Prompting (0 extra params)**
   - **Why it helps**: Fixes single-caption brittleness, paraphrase variance, negation failures (`"remove the lemon"`, `"different species"`), multi-image confusion, and PinPoint's 9-positive visual diversity.
   - **How**: Prompt `Qwen3-VL-2B` once per query (tagging `<Image 1>` / `<Image 2>` explicitly) to emit a compact structured output: (a) **3 short target captions** (each ≤40 words, safely inside SigLIP2's 64-token cap, covering concrete + generalized phrasings for multi-positive recall), (b) an optional **`exclude`** phrase for removed/replaced concepts, and (c) an **`edit_scope`** tag (`local`/`global`) to adapt `image_weight` down on large edits/multi-image queries. Average L2-normalized embeddings of the 3 positive captions, subtract `λ_neg * sim(exclude)` (e.g., `λ_neg ≈ 0.1–0.2`), and for 2-ref queries use `max` or VLM-routed reference similarity instead of raw mean-pooling.
3. **Expand Rerank Pool to Top-50/80 via Fast Multi-Candidate Listwise/Comparative VLM Reranking + α-Query Expansion (0 extra params)**
   - **Why it helps**: Unlocks Recall@25/50 and mAP@25/50 (impossible at `top_k=20`), directly counters PinPoint's visually-similar hard negatives, and boosts multi-positive recall (~9 positives/query) while cutting rerank latency.
   - **How**:
     - **Stage 1.5 (free)**: Run lightweight **α-QE / visual-neighborhood expansion** on the top-100 SigLIP2/BGE-VL embeddings (or fuse the top-3 reranked positive embeddings back into the corpus) to pull visually coherent sibling positives into the top-50 on PinPoint.
     - **Stage 2 (faster & sharper)**: Lower rerank resolution (`max_pixels` ~ `100352`–`200704`, 128–256 tokens/img) so you can rerank **top-50 to top-64**, and score candidates in **comparative batches** (e.g., 4–8 labeled candidates per pass, or calibrated `P(Yes) = softmax([Yes, No])` marginalized over `"Yes"/"yes"/" Yes"` variants) instead of isolated uncalibrated `logit(Yes) - logit(No)`. Comparative scoring directly suppresses `"Yes"` bias on hard negatives and cuts VLM forward passes 4–8×.

---

Would you like me to draft a step-by-step implementation plan to fix the `cir/data.py` bugs and update the architecture contracts/configs, or focus on any specific item above first?
