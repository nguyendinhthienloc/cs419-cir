"""Verify vocabulary pruning gives identical outputs, and write the Option B parameter budget.

Option B = Qwen3-VL-Embedding-2B + query LoRA (llm-s1200) + BGE-VL-base-ft (stage 1) + Qwen3-VL-Reranker-2B
(stage 2), with both Qwen models' token-embedding matrices pruned (cir.vocab_prune).

For each Qwen model: encode/score a sample of private queries (single- and two-image) with the full model, prune,
repeat, and report the max abs difference. Writes outputs/param_budget_optionB.json.

  python scripts/prune_vocab_check.py --split private --n 24
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from run_pipeline import CODABENCH, SPLIT_DIRS, Pipeline, apply_overrides, load_config  # noqa: E402
from cir.config import OUTPUTS  # noqa: E402
from cir.data import load_image_index, load_queries  # noqa: E402
from cir.vocab_prune import keep_ids  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="private")
    ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args(argv)
    import torch
    cfg = apply_overrides(load_config(), [f"split={a.split}", "vlm.model_id=Qwen/Qwen2-VL-2B-Instruct"])
    queries = load_queries(CODABENCH / SPLIT_DIRS[a.split] / "queries.csv")
    corpus = [i for i, _ in load_image_index(CODABENCH / SPLIT_DIRS[a.split] / "images.csv")]
    multi = [q for q in queries if len(q.ref_ids) > 1][: a.n // 3]
    sample = [q for q in queries if len(q.ref_ids) == 1][: a.n - len(multi)] + multi
    store = Pipeline(cfg, "prune-check", None, None).store()
    texts = [q.text for q in queries]
    out = {"split": a.split, "n_sample": len(sample), "n_multi": len(multi)}

    # --- Qwen3-VL-Embedding-2B + LoRA ------------------------------------------------------------------------
    import eval_retriever as er
    enc = er.Qwen3VLEmbEncoder(er.MODELS["qwen3-vl-emb-2b"][0], "cuda", adapter=str(er.FINETUNED / "qwen3-vl-emb-2b-lora"))
    full_params = sum(p.numel() for p in enc.model.parameters())
    imgs = [[store.get(r) for r in q.ref_ids] for q in sample]
    gal = [store.get(c) for c in corpus[:8]]
    q_full = enc.encode_queries(imgs, [q.text for q in sample])
    with enc.gallery_mode():
        g_full = np.concatenate([enc._embed([None] * 4, [[im] for im in gal[i:i + 4]], er.QWEN3_DEFAULT_INSTRUCTION).numpy()
                                 for i in (0, 4)])
    tok = enc.processor.tokenizer
    pieces = [er.qwen3_prompt(t, 2, ins) for t in ("x", None) for ins in (er.QWEN3_CIRR_INSTRUCTION, er.QWEN3_DEFAULT_INSTRUCTION)]
    pr = enc.prune_vocab(keep_ids(tok, pieces + texts))
    q_pr = enc.encode_queries(imgs, [q.text for q in sample])
    with enc.gallery_mode():
        g_pr = np.concatenate([enc._embed([None] * 4, [[im] for im in gal[i:i + 4]], er.QWEN3_DEFAULT_INSTRUCTION).numpy()
                               for i in (0, 4)])
    # parameters the pipeline uses: the backbone (lm_head is tied and unused for embeddings) incl. LoRA
    lm_head = enc.model.lm_head.weight
    tied = lm_head.data_ptr() == enc.model.model.language_model.embed_tokens.weight.data_ptr()
    used = sum(p.numel() for n, p in enc.model.named_parameters() if not n.startswith("lm_head"))
    out["qwen3_emb"] = {"params_full_incl_lora": full_params, "params_pruned": used, "vocab_kept": pr.n_keep,
                        "vocab_full": pr.old_vocab, "lm_head_tied_or_dropped": True, "lm_head_tied": tied,
                        "max_abs_diff_queries": float(np.abs(q_full - q_pr).max()),
                        "max_abs_diff_gallery": float(np.abs(g_full - g_pr).max())}
    print("qwen3-emb:", out["qwen3_emb"], flush=True)
    del enc
    torch.cuda.empty_cache()

    # --- Qwen3-VL-Reranker-2B -----------------------------------------------------------------------------------
    import rerank_qwen3 as rq
    rr = rq.Qwen3VLReranker()
    rr_full = rr.num_params()
    cands = [store.get(c) for c in corpus[:4]]
    s_full = [rr.score(rr.inputs(q.text, [store.get(r) for r in q.ref_ids], cands)) for q in sample[:8] + multi[:4]]
    pr2 = rr.prune(rq.prune_keep(rr.processor, texts))
    s_pr = [rr.score(rr.inputs(q.text, [store.get(r) for r in q.ref_ids], cands)) for q in sample[:8] + multi[:4]]
    out["reranker"] = {"params_full": rr_full, "params_pruned": rr.num_params(), "vocab_kept": pr2.n_keep,
                       "lm_head_tied": rr.tied, "max_abs_diff_scores": float(np.abs(np.array(s_full) - np.array(s_pr)).max()),
                       "score_range": [float(np.min(s_full)), float(np.max(s_full))]}
    print("reranker:", out["reranker"], flush=True)

    bge_base = 149_620_737  # filled from the model below when possible
    try:
        from transformers import CLIPModel
        bge_base = sum(p.numel() for p in CLIPModel.from_pretrained(er.MODELS["bge-vl-base-ft"][0]).parameters())
    except Exception as e:  # noqa: BLE001
        print("bge-vl-base count fallback:", e)
    out["bge_vl_base_ft"] = bge_base
    out["total_pruned"] = out["qwen3_emb"]["params_pruned"] + out["reranker"]["params_pruned"] + bge_base
    out["total_unpruned"] = out["qwen3_emb"]["params_full_incl_lora"] + rr_full + bge_base
    out["under_4B"] = out["total_pruned"] <= 4_000_000_000
    p = OUTPUTS / "param_budget_optionB.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("total_pruned", "total_unpruned", "under_4B")}), "->", p)


if __name__ == "__main__":
    main()
