# AI tool usage log (for the report's disclosure section)

| Date | Tool | Role | What it did |
|------|------|------|-------------|
| 2026-12-11 | Claude Code (Opus 5.5), orchestrator | Planning, integration | Requirements interview, data inspection, repo scaffold, `cir/data.py`, `cir/config.py`, architecture/contracts |
| 2026-12-11 | Claude Code subagents (3×, parallel) | Implementation | A: `cir/index.py`, `cir/retrieve.py`; B: `cir/querygen.py`, `cir/rerank.py`; C: metrics, submission, params, CLI scripts, Colab notebook, tests |
| 2026-12-11 | agy / Gemini 4 Neon (High), read-only | Review | Reviewed data layer + contracts, verified 4B param cap and model licenses (`docs/reviews/`) |
| 2026-12-11 | agy / Gemini 4 Neon (High), read-only | Review | Reviewed metrics/submission/CLI/notebook (`docs/reviews/agy_review_agentC.md`); 17 findings, fixes applied by Claude subagent C |
| 2026-12-11 | Google Colab Pro (L4 GPU) | Compute | SigLIP2 corpus indexing and VLM inference, driven via colab-mcp |
