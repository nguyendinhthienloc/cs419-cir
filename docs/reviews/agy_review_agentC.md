Read-only review complete (no files modified). Findings ranked by severity:

### Critical

1. **Guaranteed `NameError` crash in Colab Option B git cell** — [colab_run.ipynb:163](file:///D:/CIR/notebooks/colab_run.ipynb#L163), [colab_run.ipynb:173-174](file:///D:/CIR/notebooks/colab_run.ipynb#L173-L174)
   - `git()` closes over the global `token` (`replace(token, '***')`), line 173 executes `del token, auth_url`, and line 174 immediately calls `git('-C', REPO_DIR, 'log', '--oneline', '-1')`, crashing every fresh run with `NameError: name 'token' is not defined` (halting "Run all").
   - **Fix**: Wrap Option B in a function (keeping `token` out of globals) and remove the dependency on `token` after `del`, or pass the token via env/askpass (see #2).

2. **GitHub token leak vectors & missing validation in Colab git cell** — [colab_run.ipynb:158-174](file:///D:/CIR/notebooks/colab_run.ipynb#L158-L174)
   - `token` is interpolated directly into `auth_url` (passed as a CLI arg and written into `.git/config` during `git clone`). If `clone`/`pull` fails or is interrupted before `remote set-url`, `.git/config` and notebook globals retain the plaintext token (and IPython tracebacks can expose `auth_url`). Also, missing/empty/whitespace-padded `GH_TOKEN` is unchecked (`replace(None, ...)` raises `TypeError`; `replace('', '***')` corrupts output).
   - **Fix**: Validate and `.strip()` `token`, pass it only via a subprocess env + `GIT_ASKPASS` (or `git -c credential.helper=...`) inside a function so it never appears in CLI args, URLs, `.git/config`, or notebook globals:
     ```python
     def sync_repo():
         tok = (userdata.get('GH_TOKEN') or '').strip()
         if not tok:
             raise RuntimeError('Colab secret GH_TOKEN is missing or empty')
         env = {**os.environ, 'GH_TOKEN': tok, 'GIT_TERMINAL_PROMPT': '0'}
         cred = '!f() { echo username=x-access-token; echo password=$GH_TOKEN; }; f'
         def git(*args, auth=False):
             cmd = ['git', *(['-c', f'credential.helper={cred}'] if auth else []), *args]
             r = subprocess.run(cmd, capture_output=True, text=True, env=env if auth else None)
             out = (r.stdout + r.stderr).replace(tok, '***')
             if r.returncode:
                 raise RuntimeError(out)
             return out
         if not os.path.exists(REPO_DIR):
             git('clone', '-q', REPO_URL, REPO_DIR, auth=True)
         else:
             git('-C', REPO_DIR, 'pull', '-q', auth=True)
         print(git('-C', REPO_DIR, 'log', '--oneline', '-1'))
     ```

3. **Unfiltered `-inf` masked references leak into `stage1`, break JSON/rerank (`NaN`), and invalidate submissions** — [run_pipeline.py:478-487](file:///D:/CIR/scripts/run_pipeline.py#L478-L487), [run_pipeline.py:190-195](file:///D:/CIR/scripts/run_pipeline.py#L190-L195)
   - `retrieve_chunked` sets reference scores to `-np.inf`, and `topk` returns `min(K, N)` entries. Whenever `K > N - len(ref_ids)` (e.g., small corpora/tests), the masked reference image is still returned with score `-inf`. `run_retrieve` then serializes non-standard JSON `-Infinity`, stores the reference image in `s1["results"]` (failing `validate_submission`), and `final_ranking` passes `-inf` into `combine()` where `_zrow` produces `NaN` for the entire row.
   - **Fix**: Filter out non-finite scores and reference IDs when saving stage-1 results:
     ```python
     refs = set(self.queries[r].ref_ids)
     keep = [(i, float(s)) for i, s in zip(top_ids[r], top_sc[r]) if np.isfinite(s) and i not in refs]
     s1["results"][qid] = {"ids": [i for i, _ in keep], "scores": [s for _, s in keep]}
     ```

### High

4. **Stale caches when config changes (`rerank.max_pixels`, `vlm.max_pixels`, `vlm.max_new_tokens`, `vlm.dtype`, regenerated descriptions)** — [run_pipeline.py:166-170](file:///D:/CIR/scripts/run_pipeline.py#L166-L170), [run_pipeline.py:479-487](file:///D:/CIR/scripts/run_pipeline.py#L479-L487)
   - `self.rerank = self.vlm / f"rerank_{split}.jsonl"` omits `rerank.max_pixels` and `vlm.dtype` (contradicting `cir/rerank.py:101`).
   - `self.descriptions = self.vlm / f"descriptions_{split}.jsonl"` omits `vlm.max_pixels`, `vlm.max_new_tokens`, and `vlm.dtype`.
   - `self.stage1` has no fingerprint/invalidation against `descriptions`/`index`; regenerating descriptions or running `retrieve --limit N` leaves stale entries in `s1["results"]` for queries `>= N` (or all queries if `eval`/`rerank` runs without `retrieve`).
   - **Fix**: Include `px{vlm.max_pixels}_tok{vlm.max_new_tokens}_{vlm.dtype}` in `descriptions`/`desc_emb`/`stage1` cache paths and `px{rerank.max_pixels}_{vlm.dtype}` in `self.rerank`. Store a fingerprint of the description/index inputs in `stage1` and discard cached `s1["results"]` when the fingerprint changes.

5. **Rerank `ms_per_query` severely underreported on partial candidate cache hits** — [run_pipeline.py:500-516](file:///D:/CIR/scripts/run_pipeline.py#L500-L516)
   - After changing `fusion.image_weight` (e.g., Colab Cell 24 after `smoke200`, or increasing `rerank.top_k`), `cir.rerank.rerank()` skips already-cached `(qid, cand)` pairs and scores only newly entering candidates (e.g., 2 of 20). `run_rerank` sets `info["n_computed"] = len(todo)`, dividing time by `len(todo)` as if all `top_k` pairs were scored—underreporting `ms_per_query` by up to `top_k`×.
   - **Fix**: Pass `stats = {}` to `rerank(..., stats=stats)` (which already populates `stats["seconds"]` and `stats["n_pairs"]`), record `n_pairs` and `ms_per_pair`, and report `ms_per_query = round(1000 * stats["seconds"] / stats["n_pairs"] * top_k, 2)` when `stats["n_pairs"] > 0`.

6. **Retrieve `ms_per_query` overwritten on cached re-runs and polluted by non-retrieval work** — [run_pipeline.py:464-490](file:///D:/CIR/scripts/run_pipeline.py#L464-L490)
   - When `desc_emb` is already cached (`n_new == 0`, as in Colab Cell 24), `info["n_computed"] = len(self.queries)` still overwrites `stages["retrieve"]["ms_per_query"]` in `efficiency.json` with a timing that skips SigLIP text encoding.
   - Conversely, on fresh runs, the timed `stage("retrieve")` block includes encoding unused `instr_emb` when `inw == 0` (lines 469–470), computing+saving `ref_emb` for `all_queries` even under `--limit` (lines 472–474), and loading GT + computing `subset_ranks` (lines 483–485).
   - **Fix**: Move unused `instr_emb`, `all_queries` `ref_emb` persistence, `load_ground_truth`, and `subset_ranks` outside `with self.stage("retrieve")`; track text-encoding and search latencies separately (or preserve previous `ms_per_query` when `n_new < len(self.queries)`).

7. **Partial multi-shard parquet downloads skipped and `--force` is a no-op** — [fetch_data.py:27](file:///D:/CIR/scripts/fetch_data.py#L27), [fetch_data.py:34-35](file:///D:/CIR/scripts/fetch_data.py#L34-L35)
   - `not list((out / "data").glob(f"{s}-*.parquet"))` treats a split as complete if even 1 shard exists locally; an interrupted multi-shard download is never resumed and `ImageStore.from_parquet()` later crashes with missing images.
   - `snapshot_download(...)` omits `force_download=force`, so `--force` never re-downloads parquet shards.
   - **Fix**: Always call `snapshot_download(repo_id=HF_REPO, repo_type="dataset", local_dir=str(out), allow_patterns=[f"data/{s}-*.parquet" for s in splits], force_download=force)` (it is natively resumable and idempotent).

8. **Cached superset index leaks out-of-corpus IDs into retrieval and `submission.csv`** — [run_pipeline.py:398-403](file:///D:/CIR/scripts/run_pipeline.py#L398-L403), [run_pipeline.py:458-478](file:///D:/CIR/scripts/run_pipeline.py#L458-L478)
   - `run_index` accepts any cached index with `set(self.corpus_ids) <= set(ids)`, but `run_retrieve` (and `tune_fusion.py:77`) scores all `ids` in the `.npz` without filtering to `self.corpus_ids`. Extra IDs can be retrieved and written to `submission.csv`, failing validation (`ids not in corpus`).
   - **Fix**: Require `set(ids) == set(self.corpus_ids)` in `run_index`, or filter `(ids, corpus)` to `self.corpus_ids` immediately after `load_index()` in `run_retrieve` and `tune_fusion.py`.

9. **`average_precision_at_k` promotes items past rank `k` when duplicates exist (and crashes on `k <= 0`)** — [metrics.py:54-64](file:///D:/CIR/cir/metrics.py#L54-L64), [test_metrics.py:45-46](file:///D:/CIR/tests/test_metrics.py#L45-L46)
   - `_dedupe(ranking)[:k]` removes duplicates *before* slicing to `k` and assigning 1-based ranks `i`. On `["x", "x", "a"]` with `pos=["a"], k=2`, it returns `0.5` instead of `0.0` (contradicting `R@2 = 0.0`); on `["a", "a", "b"]` with `pos=["a", "b"], k=3`, it returns `1.0` instead of `(1/1 + 2/3)/2 = 0.8333` (codified in `test_duplicates_do_not_inflate_ap`). Also `k == 0` raises `ZeroDivisionError`.
   - **Fix**: Slice `ranking[:k]` first and treat already-seen items as `rel(i) = 0`:
     ```python
     pos = set(positives)
     if not pos or k <= 0:
         return 0.0
     seen: set[str] = set()
     hits, total = 0, 0.0
     for i, img in enumerate(ranking[:k], start=1):
         if img in pos and img not in seen:
             seen.add(img)
             hits += 1
             total += hits / i
     return total / min(k, len(pos))
     ```
     Update `test_duplicates_do_not_inflate_ap` to expect `(1 + 2 / 3) / 2` for `["a", "a", "b"]` (`k=3`) and add `average_precision_at_k(["x", "x", "a"], ["a"], 2) == 0.0`.

### Medium

10. **Efficiency accounting: Drive/parquet load time billed to `ms_per_query`, GB vs GiB unit mismatch, double peak-memory reset** — [run_pipeline.py:370-382](file:///D:/CIR/scripts/run_pipeline.py#L370-L382), [run_pipeline.py:404-419](file:///D:/CIR/scripts/run_pipeline.py#L404-L419), [run_pipeline.py:428-434](file:///D:/CIR/scripts/run_pipeline.py#L428-L434), [run_pipeline.py:503-516](file:///D:/CIR/scripts/run_pipeline.py#L503-L516)
    - `self.store()` parquet loading from Google Drive happens inside `with self.stage(...)` for `index`, `querygen`, and `rerank` without adding to `self._load_seconds`, inflating `ms_per_query`.
    - `stage()` computes peak GPU memory in decimal GB (`/ 1e9`), while `build_index` (`cir/index.py:109`) reports GiB (`/ 1024**3`) copied directly to `offline_indexing.peak_gpu_mem_gb` (~7.4% discrepancy).
    - `build_index` calls `reset_peak_memory_stats()` inside `stage("index")` (wiping encoder-load peak), and `stage("index")` records image indexing under `n_queries`/`ms_per_query`.
    - **Fix**: Standardize on `/ 1024**3` (GiB) at `:377`; track `self.store()` load time in `self._load_seconds` (or use `stats` dicts returned by `generate_descriptions`/`rerank`/`build_index`); do not record offline indexing as `ms_per_query`.

11. **Silent `Recall_subset` underreporting when `stage1` lacks `subset_rank` (plus `KeyError` on update)** — [run_pipeline.py:483-485](file:///D:/CIR/scripts/run_pipeline.py#L483-L485), [run_pipeline.py:555-556](file:///D:/CIR/scripts/run_pipeline.py#L555-L556), [tune_fusion.py:127](file:///D:/CIR/scripts/tune_fusion.py#L127)
    - If `retrieve` ran before `cap.rc2.<split>.json` was fetched, `s1["subset_rank"]` is empty; later `run_eval` and `tune_fusion.py --rerank` call `extend_for_subset(ranked, {})`, silently dropping any subset member ranked > 50 and underreporting `Rsub@1/2/3`. Also `:485` raises `KeyError` if an existing `stage1` JSON lacks `"subset_rank"`.
    - **Fix**: Use `s1.setdefault("subset_rank", {}).update(...)` at `:485`, and in `run_eval` / `tune_fusion.py --rerank`, verify all queries in `subsets` exist in `sub_rank` (computing `subset_ranks` on the fly from cached embeddings or raising an error if missing).

12. **Submission validator misses corrupt CSV rows (extra columns, blank lines) and non-list JSON values** — [submission.py:70-75](file:///D:/CIR/cir/submission.py#L70-L75), [submission.py:88-100](file:///D:/CIR/cir/submission.py#L88-L100)
    - `csv.DictReader` silently drops blank lines and stuffs extra columns under key `None`, so a 3-column or blank-line-polluted CSV passes `validate_submission` with `[]`.
    - In `cirr_json` mode, `list(v)` on a string value `"img1"` silently splits it into characters, non-dict JSON crashes with `AttributeError`, and `path.suffix == ".json"` is case-sensitive.
    - **Fix**: Parse CSV rows with `csv.reader` inside `validate_submission` and flag any row with `len(row) != 2` (including blank lines); check `path.suffix.lower() == ".json"`, verify `isinstance(raw, dict)` and `isinstance(v, list) and all(isinstance(x, str) for x in v)`.

13. **`run_submit` with `--limit N` marks an incomplete submission as valid** — [run_pipeline.py:578](file:///D:/CIR/scripts/run_pipeline.py#L578)
    - `validate_submission(path, self.queries, ...)` checks only the truncated `N` queries, logging `validation: OK` and writing `"problems": 0` to `efficiency.json` for a partial submission that Codabench will reject.
    - **Fix**: Record `"partial_limit": len(self.queries), "total_queries": len(self.all_queries)` in `self.eff["submission"]` and log a prominent warning when `len(self.queries) < len(self.all_queries)` (or skip/block `submit` under `--limit` unless explicitly requested).

14. **Colab path quoting, hardcoded Drive path, dropped `instruction_weight`, and T4 metadata** — [colab_run.ipynb:8](file:///D:/CIR/notebooks/colab_run.ipynb#L8), [colab_run.ipynb:115](file:///D:/CIR/notebooks/colab_run.ipynb#L115), [colab_run.ipynb:245](file:///D:/CIR/notebooks/colab_run.ipynb#L245), [colab_run.ipynb:319-320](file:///D:/CIR/notebooks/colab_run.ipynb#L319-L320), [colab_run.ipynb:338](file:///D:/CIR/notebooks/colab_run.ipynb#L338), [colab_run.ipynb:359-362](file:///D:/CIR/notebooks/colab_run.ipynb#L359-L362)
    - Unquoted `$CIR_ROOT` in `!cat`/`!head` fails if `CIR_ROOT` has spaces; Cell 8 hardcodes `/content/drive/MyDrive/cs419-cir` instead of `os.environ['CIR_ROOT']`; Cells 24/26/28 don't pass `fusion.instruction_weight` even though Cell 23 tunes it; metadata sets `"gpuType": "T4"` instead of `"A100"`.
    - **Fix**: Quote `"$CIR_ROOT/..."`, derive `ZIP` from `os.environ['CIR_ROOT']`, add `INW = 0.0` and pass `fusion.instruction_weight={INW}` in Cells 24/26/28, and set `"gpuType": "A100"` in metadata.

15. **`tune_fusion.py` grid overshoots `hi` and can evaluate `R@50`/`mAP@50` on `k < 50`** — [tune_fusion.py:33-35](file:///D:/CIR/scripts/tune_fusion.py#L33-L35), [tune_fusion.py:94](file:///D:/CIR/scripts/tune_fusion.py#L94)
    - `n = int(round((hi - lo) / step))` rounds up when fractional remainder ≥ 0.5 (e.g., `grid(0, 1, 0.6)` returns `[0.0, 0.6, 1.2] > hi`).
    - `k = stage1_k(cfg)` can be `< 50` if `output.k < 50` and `rerank.top_k < 50`, truncating `R@50`/`mAP@50`.
    - **Fix**: Use `n = int((hi - lo) / step + 1e-9)` (asserting `step > 0` and `hi >= lo`) and `k = max(50, stage1_k(cfg))`.

### Low

16. **`read_rerank` `KeyError` on missing `"cands"` and stale `n_reranked` in `efficiency.json`** — [run_pipeline.py:100-102](file:///D:/CIR/scripts/run_pipeline.py#L100-L102), [run_pipeline.py:530-539](file:///D:/CIR/scripts/run_pipeline.py#L530-L539)
    - `read_rerank` checks `"qid"` and `"scores"` but not `"cands"`; `rankings()` returns early when `rerank.enabled=false` without resetting `self.eff["n_reranked"] = 0`, leaving a stale count from earlier runs in the same `--run-name`.
    - **Fix**: Add `"cands" not in r` at `:100` (and validate lengths match); set `self.eff["n_reranked"] = 0` at `:531`.

17. **Unclosed file handles on JSON reads/writes (Google Drive FUSE hazard)** — [run_pipeline.py:115](file:///D:/CIR/scripts/run_pipeline.py#L115), [run_pipeline.py:124-125](file:///D:/CIR/scripts/run_pipeline.py#L124-L125), [run_pipeline.py:177](file:///D:/CIR/scripts/run_pipeline.py#L177), [run_pipeline.py:268](file:///D:/CIR/scripts/run_pipeline.py#L268), [run_pipeline.py:339-348](file:///D:/CIR/scripts/run_pipeline.py#L339-L348), [run_pipeline.py:409](file:///D:/CIR/scripts/run_pipeline.py#L409), [run_pipeline.py:416](file:///D:/CIR/scripts/run_pipeline.py#L416), [run_pipeline.py:487](file:///D:/CIR/scripts/run_pipeline.py#L487), [run_pipeline.py:564](file:///D:/CIR/scripts/run_pipeline.py#L564), [run_pipeline.py:599-603](file:///D:/CIR/scripts/run_pipeline.py#L599-L603), [submission.py:69](file:///D:/CIR/cir/submission.py#L69), [submission.py:98](file:///D:/CIR/cir/submission.py#L98)
    - `json.dump(..., open(..., "w"))` / `json.load(open(...))` leaves descriptors open until GC, risking un-flushed or truncated files on Google Drive FUSE.
    - **Fix**: Use `with open(...) as f:` (and write-to-temp + `os.replace` for `stage1`/`efficiency.json`).
