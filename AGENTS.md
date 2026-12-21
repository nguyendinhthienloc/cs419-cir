# CLAUDE.md: CS419 CIR project

**Start here:** read `docs/HANDOFF.md` (current state, next steps, where everything lives), then `docs/EXPERIMENTS.md`. Tool/MCP setup: `docs/TOOLING.md`.

## GPU / Colab rules (learned the hard way, 2026-12-12)

The user pays for Colab compute units (CU). An idle or lost GPU wastes their money. Follow these every time:

1. **Never leave the GPU idle.** Before a job ends, the next one must already be queued: a chained shell script, or a `while ! grep DONE ...; do sleep; done` waiter. If the GPU has spare memory (an A100 with 40 GB vs an ~8 GB job), run a second independent job in parallel.
2. **Check every few minutes** with short checks (`nvidia-smi` utilisation + log tail), never one long `sleep` poll. A check over 25 min times out the Colab tool. A check that shows 0% utilisation and no running process means the runtime was reset or the job finished: act at once.
3. **Every training run must be resumable.** Save checkpoints to Drive every ~100 steps (adapter/weights, optimizer, scheduler, step, sampler position, RNG) and use `--resume`. Saving only the "best adapter" is not enough: a reset otherwise restarts from step 0.
4. **Keep everything a fresh runtime needs on Drive, not local disk**, so a reset costs seconds:
   - code: `cs419-cir/code/cs419-cir-vN.zip`;
   - CIRR train images: `cs419-cir/data/cirr_train.zip`;
   - extra-set CSVs: `cs419-cir/data/extra/`;
   - embeddings/caches: `cs419-cir/cache/`.
   Large image sets for extra data should also be zipped to Drive after their first download.
5. **After a reset:**
   1. Remount Drive. This needs the user to click Allow, so ask right away with `timeout_ms=300000`.
   2. Restore from the Drive zips.
   3. Resume from checkpoints.
   4. Back up best adapters before relaunching. A new run overwrites `<out>/` on its first eval.
6. **Tell the user** when a runtime reset or idle GPU is detected, and what was lost.

## Project conventions
- **Logging:** log every experiment in `docs/EXPERIMENTS.md`, every source in `docs/SOURCES.md` and `docs/references.bib`, and every AI tool use in `docs/AI_USAGE.md`.
- **Drive files:** give them to the user as drive.google.com links, never `MyDrive/...` paths.
- **Data rules:** never train or tune on PinPoint. Never train on CIRR val; it is the public test set. Choose epochs on the CIRR train-dev split.
- **Budget:** at most 4B parameters in total across the final pipeline.
- **Codabench:** 5 submissions/day. The user uploads.
- **Version every artifact (naming convention):**
  - Run names: `<split>-sNN-<tag>`, NN counting that phase's submissions (`private-s01-sub10`, `private-s02-...`). Never reuse a run name.
  - Submission zips are written as `submission_<split>_<run>_<UTC yyyymmdd-HHMM>_<commit>.zip` with a `.json` manifest (commit, models, weights, argv) beside them (`cir.submission.submission_zip_name`). Never hand the user a bare `submission.zip`.
  - Code zips on Drive: `cs419-cir-vNN.zip`, NN +1 per upload, built from a commit (its hash is stamped into `cir/_version.py`).
  - Every uploaded submission gets a row in the EXPERIMENTS.md submission table: run, zip name, commit, score.
