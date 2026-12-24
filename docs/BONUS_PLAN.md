# Bonus (20%) plan: "What can you do next?"

Brief (slide 9): a prototype/MVP that turns the model into a product, an improved backbone, query-expansion, re-ranker or recommender mechanism, or a new well-motivated use case. Show it in the technical report plus a demonstration (video or web app). Graded case by case.

## Chosen direction: "Edit-to-Search" shopping assistant (web demo)

(The app was renamed **Simage** on 2026-12-24.)

A product-style MVP built on our final retrieval pipeline. It covers all three bonus axes.

1. **Product MVP (Gradio web app).** Upload or pick an image, type an edit ("same lamp but in brass", "this dress without sleeves"), and get the top-K results in about a second.
   - Shows the VLM's *imagined target caption* (the HyDE step), so users see how the system read the request (explainability).
   - A **multi-turn refinement** loop: click a result to make it the new reference, then type the next edit. That is conversational CIR, a real shopping flow.
   - **Multi-image input** ("combine the pattern of image 1 with the shape of image 2"), which PinPoint has and CIRR lacks.
   - **Negative constraints** ("not red", "no logo"). We parse the must-avoid phrase and subtract its text-embedding similarity, a cheap mechanism suggested by the PinPoint paper's negation analysis.
2. **Improved mechanism.** The same subtraction plus a cheap re-rank cascade: re-rank only when the stage-1 top-k is uncertain, i.e. the top-1/top-2 margin is small. Measure the latency/accuracy trade-off on CIRR val. This feeds the computational-efficiency part of the grade.
3. **New use case.** Interactive shopping refinement, framed as *recommender-style* retrieval: given a liked item plus a natural-language delta, retrieve substitutes. Motivated by e-commerce and Pinterest search.

Deliverables:
- `demo/app.py` (Gradio, runs on Colab with a public share link, or locally on an 8 GB GPU in lite mode);
- a 2–3 min screen-recorded video;
- a report section with screenshots and the latency table (lite vs full);
- the uncertainty-gated re-rank cascade evaluated on CIRR val (R@1 vs ms/query curve);
- negation handling evaluated on a small CIRR/FashionIQ subset whose instructions contain negation words (no PinPoint).

Galleries for the demo: CIRR val (2,297 images) plus the FashionIQ images we already have (25K, product domain), which is more shop-like.

Status log:
- 2026-12-12: plan written; demo build delegated to a Claude subagent (logged in AI_USAGE.md).
