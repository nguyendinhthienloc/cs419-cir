# Architecture and module contracts

Training-free, HyDE-style Composed Image Retrieval. Total neural parameters ≤ 4B.

```
reference image(s) + instruction
        │
        ▼
 [VLM: Qwen3-VL-2B]  ── writes a description of the TARGET image (hypothetical document)
        │
        ▼
 [SigLIP2-SO400M text tower] ─┐
 [SigLIP2 image tower] (ref) ─┤  stage 1: fused cosine scores vs. pre-built image index
        │                      │
        ▼                      ▼
   top-k candidates  ──►  [same VLM] yes/no re-rank  ──►  final top-50
```

Parameter budget: Qwen3-VL-2B (2.13B) + SigLIP2-SO400M (1.14B) = 3.27B. The re-ranker reuses the VLM.

## Paths
`cir/config.py`: `ROOT` = env `CIR_ROOT` (a Google Drive folder on Colab), else the repo.
`DATA`, `CACHE`, `OUTPUTS` live under `ROOT`. The Codabench CSVs live in the repo at `data/codabench/`.

Data on Drive (`$CIR_ROOT/data`):
- `hf/cirr_imgs/data/val-*.parquet`: public images (HF `royokong/cirr_imgs`, columns `id`, `img{bytes}`)
- `cirr_official/cap.rc2.val.json`: official CIRR val answers (local scoring + Recall_subset)

## ID conventions
- query id: `cirr:val:q:12060` (`Query.qid`)
- image id: `cirr:img:dev-244-0-img0`
- A query may have 1 or 2 reference images (`Query.ref_ids`). PinPoint has multi-image queries.

## Module contracts (do not change signatures without the orchestrator)

### `cir/data.py` (done)
`Query(qid, text, ref_ids)`, `load_queries`, `load_image_index`, `load_gt`, `load_cirr_official -> (gt, subsets)`,
`ImageStore.from_folder / from_parquet`, `.ids`, `.get(id) -> PIL.Image`.

### `cir/index.py`: retriever encoder + image index (Agent A)
```python
class SigLIPEncoder:
    def __init__(self, model_id: str, device: str = "cuda", dtype=torch.float16): ...
    def encode_images(self, images: list[PIL.Image.Image], batch_size: int = 64) -> np.ndarray  # [N, D] L2-normalised float32
    def encode_texts(self, texts: list[str], batch_size: int = 128) -> np.ndarray               # [N, D] L2-normalised float32
    def num_params(self) -> int

def build_index(store: ImageStore, enc: SigLIPEncoder, out_path: Path, batch_size=64) -> dict
    # saves npz {ids: str[N], emb: float16[N,D]}; returns stats {n, seconds, peak_mem_gb}
def load_index(path: Path) -> tuple[list[str], np.ndarray]
```
SigLIP text: use `padding="max_length", max_length=64` (SigLIP was trained that way) and truncation.

### `cir/retrieve.py`: stage-1 fusion (Agent A)
```python
def fuse_scores(text_emb: np.ndarray,          # [Q, D] description embeddings (may be the mean of several)
                ref_emb: np.ndarray,           # [Q, D] mean of each query's reference image embeddings
                corpus_emb: np.ndarray,        # [N, D]
                text_weight=1.0, image_weight=0.3,
                instr_emb: np.ndarray | None = None, instr_weight=0.0) -> np.ndarray  # [Q, N]
def mask_references(scores, queries: list[Query], corpus_ids: list[str]) -> np.ndarray   # ref images -> -inf (CIRR rule)
def topk(scores: np.ndarray, corpus_ids: list[str], k: int) -> tuple[list[list[str]], np.ndarray]  # ids and their scores
```

### `cir/querygen.py`: target description generation (Agent B)
```python
class QwenVLM:                      # one loaded model shared by querygen and rerank
    def __init__(self, model_id: str, dtype="bfloat16", device="cuda", max_pixels=401408): ...
    def num_params(self) -> int
def generate_descriptions(vlm: QwenVLM, queries: list[Query], store: ImageStore,
                          cache_path: Path, batch_size=16, max_new_tokens=64) -> dict[str, str]
    # resumable: appends JSONL {"qid","description","model"} to cache_path; skips qids already cached
```
Must support both `Qwen/Qwen2-VL-2B-Instruct` and `Qwen/Qwen3-VL-2B-Instruct` (`AutoModelForImageTextToText` + `AutoProcessor`),
greedy decoding, left padding for batching, 1 or 2 reference images per query. Prompt: describe the target image as a
short, concrete caption (objects, counts, colours, setting) that applies the instruction to the reference. Output only the caption.

### `cir/rerank.py`: VLM re-ranking (Agent B)
```python
def rerank(vlm: QwenVLM, queries: list[Query], cand_ids: list[list[str]], store: ImageStore,
           cache_path: Path, batch_size=8) -> dict[str, list[float]]
    # score per candidate = logit("Yes") - logit("No") for "Does the candidate image match the reference
    # image(s) after applying <instruction>?"; resumable JSONL cache {"qid","cands","scores"}
def combine(stage1: np.ndarray, rerank: np.ndarray, weight: float) -> np.ndarray  # z-normalise each row, then add
```

### `cir/metrics.py`, `cir/submission.py`, `cir/params.py`, CLI, data fetch, notebook (Agent C)
```python
# metrics.py: ranked: {qid: [image ids]}, gt: {qid: [positives]}
def recall_at_k(ranked, gt, ks=(1,5,10,25,50)) -> dict[str, float]    # hit if any positive in top-k
def map_at_k(ranked, gt, ks=(1,5,10,25,50)) -> dict[str, float]       # AP@k = sum_{i<=k} P(i)*rel(i) / min(k, |pos|)
def recall_subset_at_k(ranked, gt, subsets, ks=(1,2,3)) -> dict[str, float]  # rank restricted to subset members
def evaluate(ranked, gt, subsets=None) -> dict[str, float]

# submission.py
def write_submission(ranked: dict[str, list[str]], path: Path, fmt="csv", k=50) -> Path
    # csv: header "query_index,retrieved_image_id", one row per (query, image) in rank order (mirrors gt.csv)
    # cirr_json: official CIRR test-server dict {"version":"rc2","metric":"recall", pairid: [names]}
def validate_submission(path, queries, image_ids, k=50) -> list[str]   # problems found; [] = OK

# params.py
def count_params(*models) -> int ; def assert_budget(total, cap=4_000_000_000)
```
- `scripts/fetch_data.py`: downloads HF `royokong/cirr_imgs` val parquet + official `cap.rc2.val.json` into `$CIR_ROOT/data`.
- `scripts/run_pipeline.py --config configs/default.yaml --stages index,querygen,retrieve,rerank,eval,submit [--limit N]`:
  caches every stage under `$CIR_ROOT/cache/<model-tag>/`, writes `outputs/<run>/{submission.csv,metrics.json,efficiency.json}`.
  `efficiency.json` holds peak GPU memory, average latency per query per stage, offline indexing time, GPU name, params.
- `scripts/tune_fusion.py`: grid search over `image_weight` (and `rerank.weight`) on val, using cached embeddings.
- `notebooks/colab_run.ipynb`: mount Drive, clone repo, install, set `CIR_ROOT`, run the stages.
