# Option D Explained from First Principles (Learner's Guide)

This guide explains **Option D ("Fast, Controllable, Uncertainty-Aware CIR under a 4B Cap")** from the ground up — no black-box jargon — and maps every idea directly to the code in this repository.

---

## 1. The Core Problem: Composed Image Retrieval (CIR)

Normal image search takes **one** input:
- *Text-to-image:* `"red dress"` $\rightarrow$ find matching images.
- *Image-to-image:* `[photo of a dress]` $\rightarrow$ find similar photos.

**Composed Image Retrieval (CIR)** takes **both** a reference image $I_r$ and a text modification $T_m$:
> `[photo of a blue dress]` + `"same dress, but red and without sleeves"` $\rightarrow$ find the target image $I_t$ in a gallery of $N$ images (2,297 in CIRR; 109,601 in PinPoint).

Why is this hard?
- If you only search with the **image**, you get blue dresses with sleeves (ignores the edit).
- If you only search with the **text**, you get random red sleeveless dresses (loses the original style/cut).
- The model must **keep** some visual details and **change** others.

---

## 2. How Our Retrieval Engine Works (Under the Hood)

### Step A: Turning Images and Queries into Vectors (Embeddings)
Every neural retriever maps an image $g$ into a list of numbers (a vector $v_g \in \mathbb{R}^d$) normalized to length 1 ($\|v_g\| = 1$).
- Because every vector has length 1, the **dot product** $q \cdot v_g = \cos(\theta)$ measures similarity from $-1$ (opposite) to $+1$ (identical).
- **Offline indexing:** We compute $v_g$ for all $N$ gallery images **once** and save them to disk (`index_public.npz`).
- **Online search:** When a query arrives, we compute one query vector $q$, multiply $q$ against the matrix of all $N$ gallery vectors (`Q @ G.T`), and sort by highest score. That matrix multiply takes **< 0.1 ms**.

### Step B: Why We Blend 4 Models with Z-Score Fusion (`scripts/fuse_extra.py`)
Different models have different strengths:
1. **SigLIP2 + Combiner head (1.17B):** Frozen SigLIP2 encodes the image and text separately, and a small 35M neural network (the *Combiner*) learns how to mix those two vectors.
2. **BGE-VL-base (0.15B) & BGE-VL-large (0.43B):** CLIP-style models pre-trained on MegaPairs and fine-tuned end-to-end on CIRR (+ FashionIQ for base).
3. **Qwen3-VL-Embedding-2B (2.13B):** A vision-language LLM that reads the reference image and modification text *together* in one attention pass and outputs a single embedding from its last token.

**The problem with raw scores:** Model A might output cosines between `0.20` and `0.35`, while Model B outputs cosines between `0.55` and `0.85`. If you just add them, Model B dominates!

**The fix — Per-Query Z-Score Normalization:**
For each query $q$ and each model $m$, we subtract that model's mean score across the gallery ($\mu_{m,q}$) and divide by its standard deviation ($\sigma_{m,q}$):
$$z_m(q, g) = \frac{s_m(q, g) - \mu_{m,q}}{\sigma_{m,q} + \epsilon}$$
Now every model speaks the same unit ("how many standard deviations above average is image $g$?"). Then we take a weighted sum:
$$S(q, g) = \sum_m w_m \, z_m(q, g)$$

### Step C: Query-Side LoRA with a Frozen Gallery (`scripts/finetune_qwen3emb.py`)
Fine-tuning all 2.13B parameters of Qwen3-VL-Embedding-2B is slow and would force us to **re-index all 109,601 PinPoint gallery images** every time we change the model.

Instead, we use **Asymmetric Query-Side LoRA**:
1. **Freeze the base model** and precompute all gallery image vectors once (`index_train-cirr.npz`, `index_public.npz`).
2. Attach small low-rank adapter matrices (**LoRA**, $r=16$, only **17.4M trainable params** = 0.8% of the model) to the LLM layers.
3. During training, **only the query** passes through the LoRA weights. We train with **InfoNCE (cross-entropy) loss**: push the query vector $q$ toward its true target image vector $v_{g^+}$ and away from all other 16,938 gallery images in the bank (masking out the reference image so the model isn't penalized for similarity to it).
4. **Result:** Peak VRAM stays under **8.5 GiB**, gallery embeddings stay 100% compatible with the base model, and solo R@1 jumps from **51.28% → 54.48%+**.

---

## 3. The Three Pillars of Option D

Option D ties together **three** lightweight, well-motivated extensions on top of this engine:

### Pillar 1: Uncertainty-Gated Re-Ranking Cascade (`scripts/eval_cascade.py`)
**The intuition:** A VLM re-ranker (asking Qwen2-VL "Does this candidate image match the reference + edit? Yes/No") is accurate, but **slow** (~3.6 seconds per query for top-20 candidates).
- For **easy queries**, Stage 1 is already 99% sure — the #1 image has a huge score lead over #2. Calling a slow VLM here wastes time and can even *break* a correct answer!
- For **hard/ambiguous queries**, the top candidates are neck-and-neck. That's where the VLM shines.

**Two ways to measure "uncertainty" (how Option D levels this up):**
1. **Top-1 / Top-2 Margin (already built):** $\Delta = S(q, g_{(1)}) - S(q, g_{(2)})$. If $\Delta < \tau$, send to the VLM; otherwise return Stage 1 immediately.
   - *Our result:* Re-ranking only **45%** of queries cuts latency in half while keeping **58.67 vs 58.77 R@1** (+1.02 R@1 better than a random gate). Re-ranking **65%** actually *beats* 100% re-ranking (**58.84 R@1**)!
2. **Ensemble Disagreement (new addition for Option D):** Because we have 4 independent retrievers, we can check whether they *agree* on the top-1 candidate (e.g., variance of the top-1 candidate's z-scores or rank disagreement across Qwen3-Emb, BGE-VL-large, and SigLIP2). If all 4 models independently pick the same #1 image, skip the VLM; if they disagree, call the VLM!
   - *Why reviewers love this:* Single-model pipelines can't compute cross-retriever disagreement — it's a clean, principled signal native to ensembles.

### Pillar 2: Explicit Negation Handling (`demo/engine.py`)
**The intuition:** Standard vision-language models are famously bad at **negation**. If you type `"same dog, NOT on grass"`, embeddings often latch onto the word `"grass"` and retrieve *more* grass photos!
- PinPoint (CVPR 2026) specifically highlights negation as one of the hardest unsolved failure modes in CIR.

**How our mechanism works:**
1. Parse or accept a **must-avoid** phrase $T_{\text{neg}}$ (e.g., `"grass"`, `"red"`, `"logo"`).
2. Encode $T_{\text{neg}}$ into a text vector $e_{\text{neg}}$ using our retriever's text encoder.
3. Compute how strongly every gallery image $g$ matches the forbidden concept: $\cos(e_{\text{neg}}, v_g)$.
4. **Subtract** a weighted penalty from the final retrieval score:
   $$S_{\text{final}}(q, g) = S(q, g) - \lambda \, \text{z-score}\big(\cos(e_{\text{neg}}, v_g)\big)$$
- **How we validate it scientifically:** Filter CIRR val and FashionIQ val for real queries containing negation words (`"no "`, `"not "`, `"without "`, `"remove "`, `"instead of"`), and measure R@1 / R@5 / mAP@10 **before vs. after** negation subtraction!

### Pillar 3: Interactive "Edit-to-Search" Product Demo (`demo/app.py`)

(Renamed **Simage** on 2026-12-24.)
Turns the research pipeline into a real e-commerce / Pinterest-style product:
- **Fast search (~143 ms/query)** over **25,136 FashionIQ product images** (dresses, shirts, tops/tees) + CIRR natural images.
- **Multi-turn refinement:** Click any retrieved result $\rightarrow$ it becomes the new reference image $\rightarrow$ type the next edit (*conversational CIR*).
- **Multi-image composition:** Upload 2 reference images (e.g. pattern from Image 1 + shape from Image 2), matching PinPoint's multi-image setting.
- **Explainability:** Optionally display the HyDE imagined target caption so the user sees how the AI interpreted their request.

---

## 4. Putting It All Together: Why Option D Is Cohesive

| Component | User / Real-World Value | Research / Report Value |
|---|---|---|
| **Frozen-Gallery Query-Side LoRA** | No re-indexing 110K images; <8.5 GiB VRAM | Parameter-efficient asymmetric adaptation under 4B cap |
| **Margin + Disagreement Cascade** | 2× faster interactive search without losing accuracy | Novel ensemble uncertainty signal + Pareto curve |
| **Negation Subtraction** | Users can say "no logos / not red" and it actually works | Quantitative eval on negation slice (CIRR + FashionIQ) |
| **Edit-to-Search Gradio App** | Live 25K-product interactive demo + 2–3 min video | Concrete MVP for CS419 +20% bonus / Demo track |
