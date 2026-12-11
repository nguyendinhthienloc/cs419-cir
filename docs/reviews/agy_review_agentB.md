I'll start by reading `docs/ARCHITECTURE.md` for project context and then inspect `cir/querygen.py`, `cir/rerank.py`, and `tests/test_rerank.py`.
I've read all four files. Before compiling the review, I'll check the installed `transformers` version and inspect the exact `Qwen2VL` / `Qwen3VL` model and processor signatures so my findings on `transformers 5.27` APIs are verified against the actual library behavior.
Found `transformers 5.x` in `.venv`—I'll read its `Qwen2VL` and `Qwen3VL` modeling and processing internals directly to verify left-padding, mRoPE, `model.model` backbone behavior, and `size` routing.
Read-only review of [cir/querygen.py](file:///D:/CIR/cir/querygen.py), [cir/rerank.py](file:///D:/CIR/cir/rerank.py), and [tests/test_rerank.py](file:///D:/CIR/tests/test_rerank.py) (verified against `transformers 5.27.0` in `.venv` for `Qwen2-VL` and `Qwen3-VL`). No files were modified.

---

### High Severity

1. **Rerank throughput & accuracy: candidate image placed *before* the edit instruction, plus $K\times$ redundant decode/resize/ViT/prefix work** — [cir/rerank.py:37-44](file:///D:/CIR/cir/rerank.py#L37-L44), [cir/rerank.py:96-101](file:///D:/CIR/cir/rerank.py#L96-L101), [cir/rerank.py:146-148](file:///D:/CIR/cir/rerank.py#L146-L148)
   - **Problem (f, e):** Because Qwen2-VL/3-VL are causal decoders, placing the candidate image before `Instruction: "..."` prevents candidate visual tokens from attending to the instruction across all 28 LLM layers. Meanwhile, for $K=20\text{–}50$ candidates per query, the exact same reference image(s) are JPEG-decoded, bicubic-resized, patchified, ViT-encoded, and LLM-prefilled $K$ times (and popular candidates across queries are re-decoded/resized dozens of times).
   - **Fix:**
     1. Reorder [cir/rerank.py:37-44](file:///D:/CIR/cir/rerank.py#L37-L44) to `[Ref image(s)] -> Instruction -> [Candidate image] -> Question`.
     2. Add an in-memory LRU cache (keyed by `(image_id, max_pixels)`) for resized PIL images or preprocessed `(pixel_values, image_grid_thw)` (~2.3k unique CIRR val images ≈ 350 MB RAM; eliminates ~99% of decode/resize).
     3. Deduplicate unique images per batch before `visual` (passing `mm_encoder_outputs={"image": ...}`, natively supported by `Qwen2VLModel` and `Qwen3VLModel` in `transformers 5.27`) — cuts ViT compute ~2× for 1-ref and ~2.5× for 2-ref queries.
     4. Prefill the shared `[Ref image(s) + Instruction]` prefix once per query with `use_cache=True`, then tile/reuse that KV cache across candidate batches (~2× LLM prefill speedup).

2. **L4 throughput: `attn_implementation="sdpa"` triggers a per-image Python loop + GPU→CPU sync in every ViT layer** — [cir/querygen.py:34-35](file:///D:/CIR/cir/querygen.py#L34-L35), [cir/querygen.py:53-55](file:///D:/CIR/cir/querygen.py#L53-L55)
   - **Problem (e):** In `transformers 5.27`, `Qwen3VLVisionAttention` (and `Qwen2VL` vision attention) only uses packed varlen `cu_seqlens` under FlashAttention; under `sdpa`, every ViT layer executes `lengths.tolist()` (blocking GPU→CPU sync) and loops over each image individually (~27 syncs and ~1,500+ small SDPA launches per batch of 32 rerank pairs). Also `use_kernels=False` is hardcoded for Windows even when running on Linux/Colab L4.
   - **Fix:** Default `attn_implementation` to `"flash_attention_2"` when `flash_attn` is importable on CUDA (fallback `"sdpa"`), and enable `use_kernels=True` on Linux when `triton` is available (typically **1.5–2.5×** faster ViT on L4 Ada Lovelace).

3. **L4 throughput: small default batch sizes, oversized default `rerank_max_pixels`, no length bucketing, and synchronous CPU→GPU pipeline** — [cir/querygen.py:44](file:///D:/CIR/cir/querygen.py#L44), [cir/querygen.py:86](file:///D:/CIR/cir/querygen.py#L86), [cir/querygen.py:168-169](file:///D:/CIR/cir/querygen.py#L168-L169), [cir/querygen.py:249](file:///D:/CIR/cir/querygen.py#L249), [cir/rerank.py:97-98](file:///D:/CIR/cir/rerank.py#L97-L98), [cir/rerank.py:108](file:///D:/CIR/cir/rerank.py#L108)
   - **Problem (e):** A 2B bf16 model uses ~4.3 GB of a 24 GB L4; `rerank(batch_size=8)` and `generate_descriptions(batch_size=16)` leave >15 GB idle. `rerank_max_pixels` defaults to `401408` (~400–512 visual tokens/img → ~1,100–1,600 tokens/pair). Mixing 1-ref and 2-ref queries or varied aspect ratios in the same batch wastes left-padding FLOPs and breaks `group_images_by_shape` batching. Main-thread decode/resize + blocking `.to(device)` stalls the GPU between batches (especially fatal in 1-step `rerank`).
   - **Fix:**
     - Raise L4 defaults to `querygen batch_size=32–48`, `rerank batch_size=32–64`, and `rerank_max_pixels=131072–200704` (~128–200 visual tokens/img; **~2–3×** faster rerank).
     - Sort `todo` / `pairs` by `(len(q.ref_ids), image_area_or_aspect)` before batching (minimizes left padding and maximizes `tvF.resize` shape-grouping).
     - Prefetch 2–3 encoded batches in a `ThreadPoolExecutor(max_workers=2–4)` and transfer with `pin_memory()` + `.to(device, non_blocking=True)`.

4. **Cache resume poisoning: caches are unkeyed on prompt / `max_pixels` / `max_new_tokens`, and missing `"model"` defaults to the current model** — [cir/querygen.py:261-263](file:///D:/CIR/cir/querygen.py#L261-L263), [cir/querygen.py:278-279](file:///D:/CIR/cir/querygen.py#L278-L279), [cir/rerank.py:119](file:///D:/CIR/cir/rerank.py#L119), [cir/rerank.py:127-130](file:///D:/CIR/cir/rerank.py#L127-L130), [cir/rerank.py:154-155](file:///D:/CIR/cir/rerank.py#L154-L155)
   - **Problem (d):**
     - `r.get("model", vlm.model_id) == vlm.model_id` silently accepts rows with no `"model"` field as belonging to the current model.
     - Neither cache records `max_pixels`, prompt hash, or `max_new_tokens`. In `rerank`, resuming after changing `max_pixels` or the prompt (e.g., expanding top-20 → top-50) merges old and new candidate scores *within the same query*, corrupting row-wise z-normalization.
     - `generate_descriptions` permanently caches empty strings (`clean_caption -> ""`) as done ([cir/querygen.py:277-279](file:///D:/CIR/cir/querygen.py#L277-L279)).
   - **Fix:** Require exact `r.get("model") == vlm.model_id`; include a short config fingerprint `{"model", "max_pixels", "prompt_hash", ...}` on each JSONL row and ignore mismatched entries on load; do not cache (or fall back to raw/instruction on) empty captions.

5. **HyDE prompt leaks negated/removed nouns into SigLIP2 captions and omits CIRR framing/pose/spatial cues** — [cir/querygen.py:106-113](file:///D:/CIR/cir/querygen.py#L106-L113), [cir/querygen.py:137-139](file:///D:/CIR/cir/querygen.py#L137-L139)
   - **Problem (f):** For CIRR edits like *"remove the person"* or *"change grass to snow"*, 2B VLMs commonly output *"a dog on snow instead of grass, with the person removed"*. SigLIP2 attends to the negated nouns (`person`, `grass`), pulling retrieval back toward the reference/distractors. The prompt also omits camera framing/zoom, pose/action, and spatial layout (frequent CIRR edits), and `_PREFIX_RE` misses `"The target image shows ..."`.
   - **Fix:** Update `QUERYGEN_PROMPT` to explicitly require a standalone literal photo caption (15–30 words, one sentence) covering objects, exact counts, colors, actions/poses, spatial layout, camera framing, and background/setting, and explicitly forbid edit/negation phrasing (*"Describe only what IS visible; never mention the reference image, the edit, or removed/replaced items — avoid words like 'instead', 'removed', 'changed', 'without', 'no longer', or 'The target image shows'."*). For `n_refs > 1`, say *"combining/editing the reference images as instructed"*.

---

### Medium Severity

6. **Rerank prompt lacks strict verification criteria and single-token constraint (2B "Yes" bias + mass leakage)** — [cir/rerank.py:18-21](file:///D:/CIR/cir/rerank.py#L18-L21)
   - **Problem (f, c):** On CIRR subsets, distractors look visually similar to the reference image without satisfying the exact edit (or match the edit text with the wrong subject). Asking only *"Does the candidate image show the reference image after applying this instruction? Answer Yes or No."* lets a 2B VLM lean "Yes" on near-duplicates and spill first-token probability onto preamble tokens (`"Based..."`, `"The..."`), degrading `logsumexp(Yes) - logsumexp(No)` calibration.
   - **Fix:** Add a brief system prompt (`"You are a strict image retrieval judge. Reply with a single word: Yes or No."`) and tighten `RERANK_QUESTION` to require BOTH that (1) the exact edit (counts, added/removed objects, colors, background, pose/framing) is visible in the candidate image AND (2) unchanged visual identity from the reference image(s) is preserved, ending with `"Reply with only Yes or No."`.

7. **Missing newline/whitespace delimiters between labels, vision blocks, and question text** — [cir/querygen.py:127-134](file:///D:/CIR/cir/querygen.py#L127-L134), [cir/rerank.py:36-44](file:///D:/CIR/cir/rerank.py#L36-L44)
   - **Problem (b):** Qwen2-VL/3-VL Jinja templates trim whitespace (`{{- ... -}}`), rendering `Image 1 (reference):<|vision_start|><|image_pad|><|vision_end|>Candidate image:<|vision_start|><|image_pad|><|vision_end|>Image 1 is...` with zero separators between consecutive blocks.
   - **Fix:** Add explicit newlines (`"Image 1 (reference):\n"`, `"\nCandidate image:\n"`, `"\n" + question`).

8. **Left-padding & `use_cache` fragility in `encode()` and `_answer_logits()`** — [cir/querygen.py:49](file:///D:/CIR/cir/querygen.py#L49), [cir/querygen.py:84-85](file:///D:/CIR/cir/querygen.py#L84-L85), [cir/rerank.py:77-85](file:///D:/CIR/cir/rerank.py#L77-L85)
   - **Problem (a, c):**
     - `encode()` relies purely on mutable `tokenizer.padding_side = "left"` set in `__init__` without passing `padding_side="left"` or asserting `inputs["attention_mask"][:, -1].all()`; if right-padding ever occurs, `[:, -1, :]` silently scores `<|endoftext|>` pad tokens.
     - In `transformers 5.27`, `Qwen3VLModel.forward` has no `use_cache` parameter, so `backbone(**inputs, use_cache=False)` forwards `use_cache=False` through `**kwargs` into `Qwen3VLVisionModel` and vision attention (currently absorbed by `**kwargs`, but brittle). Also `head.weight[ids]` assumes `head` is on the same device as `h` (breaks if `device_map="auto"` spans devices).
   - **Fix:** Pass `text_kwargs={"padding": True, "padding_side": "left"}` (and `images_kwargs={"size": size}` instead of deprecated flat `size=size`) in [cir/querygen.py:84-85](file:///D:/CIR/cir/querygen.py#L84-L85); assert `inputs["attention_mask"][:, -1].all()` (or gather at the true last non-pad index) in `_answer_logits`; use `head.weight[ids].to(h.device, torch.float32)`.

9. **`combine()` and cache deserialization mishandle non-finite values and malformed JSONL rows** — [cir/rerank.py:127-130](file:///D:/CIR/cir/rerank.py#L127-L130), [cir/rerank.py:154](file:///D:/CIR/cir/rerank.py#L154), [cir/rerank.py:167-191](file:///D:/CIR/cir/rerank.py#L167-L191), [cir/querygen.py:179-194](file:///D:/CIR/cir/querygen.py#L179-L194), [cir/querygen.py:261-263](file:///D:/CIR/cir/querygen.py#L261-L263)
   - **Problem (c, d):**
     - If `stage1[:, :r]` contains `-inf` (e.g., from `mask_references` when valid candidates `< R`) or a rerank score is `NaN`, `_zrow()` sets `mu = -inf/NaN` and poisons the entire query row with `NaN`. `json.dumps` also serializes `NaN` by default (`allow_nan=True`).
     - In `read_jsonl` / cache loaders: valid JSON that isn't a dict or misses `"description"`/`"cands"`/`"scores"` raises `AttributeError`/`KeyError`; `len(r["cands"]) != len(r["scores"])` silently drops entries via `zip`; mid-file corrupt lines are silently ignored with no warning.
   - **Fix:** Compute `_zrow` over finite entries only (preserving `-inf` masks); pass `allow_nan=False` to `json.dumps` (or guard `math.isfinite(s)`); validate `isinstance(r, dict)` and required keys/equal lengths on load, logging a warning on skipped lines.

10. **Zero unit-test coverage for actual batching, left-padding slicing, `_answer_logits`, `_score_batch`, and `rerank` resume edge cases** — [tests/test_rerank.py:106-223](file:///D:/CIR/tests/test_rerank.py#L106-L223)
    - **Problem (a, c, d):** Every test monkeypatches `_generate_batch` and `_score_batch` completely, leaving `QwenVLM.encode`, `out[:, input_ids.shape[1]:]`, `_answer_logits` (both fast and fallback paths), `logsumexp` scoring, `rerank` model-filtering/truncated-line resume, and `combine` with `-inf` in the head untested.
    - **Fix:** Add lightweight tensor-only unit tests (no model download) using a tiny fake processor/model with heterogeneous left-padded sequence lengths verifying: (i) generated-token slicing per row, (ii) `_answer_logits` last-position indexing in float32 vs fallback, (iii) `logsumexp(Yes) - logsumexp(No)` math, (iv) `rerank` cache model-filtering + truncated-line recovery, and (v) `combine` with `-inf` in `stage1[:, :r]`.

---

### Low Severity / Defensive

11. **Unescaped special tokens in `instruction` can crash batch validation** — [cir/querygen.py:79-85](file:///D:/CIR/cir/querygen.py#L79-L85), [cir/querygen.py:124-125](file:///D:/CIR/cir/querygen.py#L124-L125), [cir/rerank.py:42-43](file:///D:/CIR/cir/rerank.py#L42-L43)
    - **Problem (b):** `ProcessorMixin.validate_inputs` counts literal occurrences of `<|image_pad|>` in the text; a noisy instruction containing it raises `ValueError` for the entire batch.
    - **Fix:** Strip `self.processor.image_token` / special tokens from `instruction` before templating (or pass `sanitize_control_tokens=True` in `transformers 5.27`).

12. **Minor processor / I/O cleanups** — [cir/querygen.py:79-80](file:///D:/CIR/cir/querygen.py#L79-L80), [cir/querygen.py:98-102](file:///D:/CIR/cir/querygen.py#L98-L102), [cir/querygen.py:272](file:///D:/CIR/cir/querygen.py#L272), [cir/rerank.py:145](file:///D:/CIR/cir/rerank.py#L145)
    - **Problem (b, d, e):** `apply_chat_template` is called in a Python loop instead of batched (`apply_chat_template(messages_list, ...)`); `_set_pixel_budget` overwrites `SizeDict` with a plain `dict`; `open_append(cache_path)` creates/touches the cache file even when `todo`/`pairs` is empty; passing `enable_thinking=False` defensively (when supported by the template) avoids future thinking-checkpoint regressions.
    - **Fix:** Batch `apply_chat_template`, skip `open_append` when `todo`/`pairs` is empty, and preserve `SizeDict` (or rely on `images_kwargs={"size": size}`).

---

### Verified Correct (no changes needed)
- **Left-padded slicing & M-RoPE (`transformers 5.27`):** `out[:, inputs["input_ids"].shape[1]:]` ([cir/querygen.py:174](file:///D:/CIR/cir/querygen.py#L174)) and `[:, -1, :]` ([cir/rerank.py:79](file:///D:/CIR/cir/rerank.py#L79)) are exact under left padding; both `Qwen2VLModel.get_rope_index` and `Qwen3VLModel.get_rope_index` mask out left-pad positions via `attention_mask` and recompute cleanly when `cache=None`.
- **Flat image alignment across mixed 1-ref / 2-ref batches:** `flat = [im for ims in images_list for im in ims]` ([cir/querygen.py:81](file:///D:/CIR/cir/querygen.py#L81)) aligns 1:1 with `get_text_with_replacements`, `masked_scatter`, and `get_rope_index` (each image is bounded by `<|vision_start|>...<|vision_end|>` so `itertools.groupby` never merges adjacent images).
- **Float32 `lm_head` projection math:** `h @ head.weight[ids].float().T` ([cir/rerank.py:80](file:///D:/CIR/cir/rerank.py#L80)) matches `lm_head` (final RMSNorm is inside `self.model`, no logit softcap/bias) while avoiding `[B, S, 151k]` logit materialization and bf16 quantization ties; `logsumexp(Yes) - logsumexp(No)` ([cir/rerank.py:103](file:///D:/CIR/cir/rerank.py#L103)) is exact log-odds over the variant set.
