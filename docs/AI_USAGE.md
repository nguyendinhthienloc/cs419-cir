# AI tool usage log (for the report's disclosure section)

| Date | Tool | Role | What it did |
|------|------|------|-------------|
| 2026-12-11 | Claude Code (Opus 5.5), orchestrator | Planning, integration | Requirements interview, data inspection, repo scaffold, `cir/data.py`, `cir/config.py`, architecture/contracts |
| 2026-12-11 | Claude Code subagents (3×, parallel) | Implementation | A: `cir/index.py`, `cir/retrieve.py`; B: `cir/querygen.py`, `cir/rerank.py`; C: metrics, submission, params, CLI scripts, Colab notebook, tests |
| 2026-12-11 | agy / Gemini 4 Neon (High), read-only | Review | Reviewed data layer + contracts, verified 4B param cap and model licenses (`docs/reviews/`) |
| 2026-12-11 | agy / Gemini 4 Neon (High), read-only | Review | Reviewed metrics/submission/CLI/notebook (`docs/reviews/agy_review_agentC.md`); 17 findings, fixes applied by Claude subagent C |
| 2026-12-11 | Google Colab Pro (L4 GPU) | Compute | SigLIP2 corpus indexing and VLM inference, driven via colab-mcp |
| 2026-12-11 | Claude subagent F | Fine-tunes BGE-VL-base end to end on CIRR train (+extra sets) | scripts/finetune_bgevl.py |
| 2026-12-11 | Claude subagent G | Sources extra public CIR training data (FashionIQ, LaSCo, MegaPairs subset); multi-set training | scripts/fetch_extra_data.py, embed_train/train_combiner |
| 2026-12-11 | Claude subagent H | Literature/model survey (≤4B models, newest CIR datasets) | docs/research/cir_landscape_2026.md |
| 2026-12-12 | Claude subagent K (Opus 5.5) | Bonus: Edit-to-Search demo + re-rank cascade | `demo/engine.py` (lite/full retrieval, negation, multi-image, gallery caches), `demo/app.py` (Gradio UI, multi-turn), `scripts/eval_cascade.py` (uncertainty-gated re-rank sweep), tests (`test_demo_engine.py`, `test_eval_cascade.py`), `demo/README.md`; local smoke run on 200 CIRR val images |
| 2026-12-12 | Claude subagent L (Opus 5.5) | Query-side LoRA fine-tune of Qwen3-VL-Embedding-2B | `scripts/finetune_qwen3emb.py` (peft LoRA on the LLM projections, InfoNCE vs a frozen cached base-model target bank, train-dev selection); `qwen3-vl-emb-2b-ft` in `eval_retriever.py` (adapter for queries, base-model gallery cache reused) and `fuse_extra.EXTRA_IDS`; `tests/test_finetune_qwen3emb.py`; local smoke run on CIRR val only (artifacts deleted) |
| 2026-12-21 | Claude Code (Opus 5.5), orchestrator | PinPoint private phase | Explained why public scores don't carry over; inspected the private CSVs; added the `private` split (`run_pipeline.py`, `eval_retriever.py`), URL image locations + gray placeholders (`cir/data.py`), `CIR_IMAGE_ROOT`, `scripts/fetch_pinpoint.py`, `scripts/embed_siglip_split.py`, `--split`/`--neg-lambda` in `write_fused.py`; versioned submission names + manifests (`cir/submission.py`, `cir/_version.py`); repo tidy-up (README, HANDOFF, brief moved to `docs/`) |
| 2026-12-21 | Google Colab (CPU, then L4 GPU), driven via colab-mcp | Compute | Downloaded 109,598 PinPoint images (9.2 min); embedded them with SigLIP2, BGE-VL-large/base-ft and Qwen3-VL-Emb-2B + LoRA (3 h 43 min); wrote private submissions s01 (Sub #10 recipe) and s02 (no instruction term); ran the demo with a public Gradio link |
| 2026-12-21 | Claude Code web-fetch subagent | Lookup | Tried the Codabench competition API for phase settings (empty response) |
