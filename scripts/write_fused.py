"""Write the fused (SigLIP block + BGE-VL) top-50 ranking as a Codabench submission plus a json with scores.

Weights from scripts/fuse_extra.py on full CIRR val: SigLIP block (caption 1, ref 0, instruction 3, combiner 5)
z-normed with weight 1, BGE-VL-large 0.75, BGE-VL-base 1.0.
Run from the repo root with CIR_ROOT set:  python scripts/write_fused.py
"""
import json
import sys

import numpy as np

sys.path.insert(0, 'scripts'); sys.path.insert(0, '.')
from fuse_extra import *  # noqa: E402,F401,F403
from cir.config import OUTPUTS  # noqa: E402
from cir.metrics import evaluate  # noqa: E402
from cir.submission import validate_submission, write_submission  # noqa: E402

cfg = apply_overrides(load_config(str(REPO / 'configs' / 'default.yaml')), ['vlm.model_id=Qwen/Qwen2-VL-2B-Instruct'])
split = 'public'
queries = load_queries(CODABENCH / SPLIT_DIRS[split] / 'queries.csv')
corpus_ids = [i for i, _ in load_image_index(CODABENCH / SPLIT_DIRS[split] / 'images.csv')]
pos = {c: j for j, c in enumerate(corpus_ids)}
W = dict(siglip=(1, 0, 3, 5), w=(1.0, 0.75, 1.0))
sources = [SigLIPBase(cfg, split, corpus_ids, W['siglip'], device='cuda' if __import__('torch').cuda.is_available() else 'cpu'),
           Extra('bge-vl-large', split, corpus_ids), Extra('bge-vl-base', split, corpus_ids)]
assert all(all(s.has(q) for s in sources) for q in queries)
ranked, scores = {}, {}
for s in range(0, len(queries), 512):
    qs = queries[s:s + 512]
    qids = [q.qid for q in qs]
    S = mask_refs(weighted_sum([znorm_rows(src.scores(qids)) for src in sources], W['w']), qs, pos)
    for r, q in enumerate(qs):
        top = [j for j in np.argsort(-S[r], kind='stable')[:50] if np.isfinite(S[r, j])]
        ranked[q.qid] = [corpus_ids[j] for j in top]
        scores[q.qid] = [float(S[r, j]) for j in top]
out = OUTPUTS / 'public-fused-bge'
out.mkdir(parents=True, exist_ok=True)
gt, subsets = load_ground_truth(split)
if gt:
    m = evaluate(ranked, gt, subsets)
    print({k: round(v, 2) for k, v in m.items() if not k.startswith('Rfrac')})
    json.dump(m, open(out / 'metrics.json', 'w'), indent=1)
p = write_submission(ranked, out / 'submission.csv', fmt='codabench')
print('validation:', validate_submission(p, queries, corpus_ids) or 'OK')
json.dump({'weights': W, 'ranked': ranked, 'scores': scores}, open(out / 'stage1_fused.json', 'w'))
print('wrote', out)
