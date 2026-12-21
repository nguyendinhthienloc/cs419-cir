"""SigLIP block caches for a split, without VLM captions (Sub #10 gives captions weight 0).

Writes what fuse_extra.SigLIPBase / write_fused.py read for --siglip-weights 0,0,inw,cw:
  cache/<retriever>/index_<split>.npz       SigLIP2 image index (run_pipeline.run_index; resumes if cached)
  cache/<retriever>/ref_emb_<split>.npy     mean of each query's reference image embeddings (as run_retrieve)
  cache/<retriever>/instr_emb_<split>.npy   SigLIP2 text embeddings of the instructions

  python scripts/embed_siglip_split.py --split private      # PinPoint; set CIR_IMAGE_ROOT to the image folder
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pipeline import (Pipeline, apply_overrides, load_config, load_corpus_index, log,  # noqa: E402
                          ref_embeddings, save_emb)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="private")
    ap.add_argument("--device", default=None)
    ap.add_argument("--text-batch", type=int, default=128)
    a = ap.parse_args(argv)

    cfg = apply_overrides(load_config(), [f"split={a.split}", "vlm.model_id=Qwen/Qwen2-VL-2B-Instruct"])
    P = Pipeline(cfg, f"{a.split}-siglip", None, a.device)
    t = time.time()
    P.run_index()
    log(f"index done in {time.time() - t:.0f}s")
    p = P.paths
    ids, corpus = load_corpus_index(p.index, P.corpus_ids)
    R = ref_embeddings(P.all_queries, ids, corpus)
    save_emb(p.ref_emb, {q.qid: R[i] for i, q in enumerate(P.all_queries)},
             {q.qid: "|".join(q.ref_ids) for q in P.all_queries})
    P._text_emb(p.instr_emb, {q.qid: q.text for q in P.queries}, a.text_batch)
    log(f"wrote {p.ref_emb} and {p.instr_emb}")


if __name__ == "__main__":
    main()
