# Codabench project: Composed Image Retrieval (CIR)

Source: [CS419-Project-Description.pdf](CS419-Project-Description.pdf) (CS419, 24APCS, Fall 2026).

## Task
- **Input:** a reference image (or several) plus a text modification query, e.g. "same dress but in red".
- **Output:** a ranked list of K image IDs (1 ≤ K ≤ 50).
- **Data:** CIRR (train + public test). PinPoint (Mahadev et al., 2026) is the **private test set and must NOT be used for training**. Any other publicly licensed dataset is allowed, but it must be declared in the report.
- **Metrics:** mAP@K and Recall@K for K = 1, 5, 10, 25, 50. The final aggregate is still "under discussion".

## Hard constraints
- Only open-source, open-weight models. **No proprietary APIs.**
- **The pipeline may have at most 4B parameters in total**, counting every neural model in it.
- Fully automatic inference: no human in the loop.
- Submissions only from the team captain's account. There are daily and overall submission limits.
- Predictions must come from the method described in the report, and a README must reproduce them.

## Grading
- 60% system performance: retrieval quality ranked against other teams, plus efficiency. Report peak memory, average latency per query, hardware used, and offline indexing cost separately.
- 40% report: originality and depth of analysis. The system should at least match the baselines.
- +20% bonus: a next step such as an MVP, a demo, a better re-ranker or query expansion, or a new use case.
- Disclose any AI tools you used.

## Timeline
| Date | Milestone |
|------|-----------|
| Nov 18, 2026 | Team captain registration (passed) |
| Nov 23, 2026 | Codabench server opened (passed) |
| **Dec 23, 2026** | **Final Codabench submission** |
| **Dec 31, 2026** | **Technical report + source code** |

## Link to the seminar (worth exploring)
HyDE's idea of generating the target and then searching with it carries over to CIR. Training-free zero-shot CIR methods such as CIReVL (Karthik et al., ICLR 2024) caption the reference image, ask an LLM to rewrite that caption with the modification text into a **description of the target image**, and retrieve with CLIP text-to-image. The generated caption plays the role of HyDE's hypothetical document. Check the parameter count of the captioner + LLM + CLIP against the 4B cap.

## Still unknown (fill in)
- Codabench competition URL and submission file format
- Team members; whether the team has a GPU
- Current baseline scores on the CIRR public test

## Repository layout
- `cir/`: pipeline package (data, index, retrieve, querygen, rerank, metrics, submission)
- `scripts/`: data fetch, pipeline CLI, fusion tuning
- `notebooks/colab_run.ipynb`: end-to-end run on Colab with data on Google Drive
- `data/codabench/`: Codabench CSVs (queries, image index, train gt)
- `docs/ARCHITECTURE.md`: design and module contracts; `docs/AI_USAGE.md`: AI disclosure log
