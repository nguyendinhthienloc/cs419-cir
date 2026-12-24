"""Figures for the report and the demo video -> report/figures/{feedback,cascade,examples}.{pdf,png}.

    python scripts/report_figures.py        reads outputs/feedback/feedback.json; cascade numbers: EXPERIMENTS.md section 16;
                                            examples: cached zero-shot query embeddings (eval_retriever.py) + CIRR images
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
BLUE, ORANGE, AQUA, GRAY, INK, SOFT = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e8e8e8", "axes.axisbelow": True,
                     "pdf.fonttype": 42})

# share re-ranked, estimated ms/query, R@1 with the margin gate, R@1 with a random gate
CASCADE = [(0, 336, 56.92, 56.92), (20, 1049, 57.47, 57.42), (35, 1583, 58.50, 57.68), (45, 1938, 58.67, 57.65),
           (65, 2650, 58.84, 58.15), (100, 3896, 58.77, 58.77)]


def line(ax, x, y, color, marker, label):
    ax.plot(x, y, color=color, marker=marker, lw=2, ms=6, mec="white", mew=1, label=label, clip_on=False, zorder=3)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def feedback():
    m = json.loads((ROOT / "outputs/feedback/feedback.json").read_text())["methods"]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for key, label, c, mk in (("more + less", "More + less", AQUA, "o"), ("more", "More only", BLUE, "s"),
                              ("less", "Less only", ORANGE, "^"), ("next page", "Next page (no feedback)", GRAY, "D")):
        line(ax, [1, 2, 3, 4], m[key]["success"], c, mk, label)
    for key, dy in (("more + less", 5), ("next page", -11)):
        ax.annotate(f"{m[key]['success'][3]:.1f}", (4, m[key]["success"][3]), (0, dy), textcoords="offset points",
                    ha="center", color=INK)
    ax.set(xlabel="Pages of 10 results seen", ylabel="Queries with target found (%)", xticks=[1, 2, 3, 4], ylim=(82, 100))
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    save(fig, "feedback")


def cascade():
    _, ms, margin, rand = zip(*CASCADE)
    s = [v / 1000 for v in ms]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    line(ax, s, margin, BLUE, "o", "Re-rank the least certain queries")
    line(ax, s, rand, GRAY, "D", "Re-rank random queries")
    for i in (3, 5):
        ax.annotate(f"{CASCADE[i][0]}%", (s[i], margin[i]), (0, 6), textcoords="offset points", ha="center", color=INK)
    ax.set(xlabel="Estimated time per query (s)", ylabel="CIRR val R@1 (%)", ylim=(56.5, 59.2), xlim=(0, 4))
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    save(fig, "cascade")


# CIRR val query index -> what the row shows
EXAMPLES = [(465, "Success"), (2291, "Pose"), (1009, "Relative count"), (1315, "Negation"), (1062, "Several right answers")]


def examples(top=3):
    import sys

    sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "demo")]
    import engine as E
    import eval_feedback as ef
    import numpy as np
    from PIL import Image
    from fuse_extra import (CACHE, CODABENCH, load_emb, load_ground_truth, load_image_index, load_queries,
                            znorm_rows)

    qs = load_queries(CODABENCH / "public-inputs" / "queries.csv")
    ids = [i for i, _ in load_image_index(CODABENCH / "public-inputs" / "images.csv")]
    gt, _ = load_ground_truth("public")
    S = 0
    for m in ("Qwen__Qwen3-VL-Embedding-2B", "BAAI__BGE-VL-large", "BAAI__BGE-VL-base"):
        r, _ = load_emb(CACHE / m / "cq_emb_public.npy")
        S = S + znorm_rows(np.stack([r[qs[n].qid] for n, _ in EXAMPLES]) @ ef.load_index(m, ids).T)
    gal = E.open_gallery("cirr-val")
    fig, axes = plt.subplots(len(EXAMPLES), top + 2, figsize=(7.0, 1.32 * len(EXAMPLES)),
                             gridspec_kw=dict(hspace=0.36, wspace=0.05))
    for row, (n, kind) in enumerate(EXAMPLES):
        q, target = qs[n], gt[qs[n].qid][0]
        S[row][ids.index(q.ref_ids[0])] = -np.inf
        order = [ids[j] for j in np.argsort(-S[row])]
        print(n, kind, "| target rank", order.index(target) + 1, "|", q.text)
        axes[row][0].text(0, 1.06, f"{kind}: \u201c{q.text}\u201d  Target at rank {order.index(target) + 1}.",
                          transform=axes[row][0].transAxes, fontsize=8, color=INK)
        for ax, i in zip(axes[row], [q.ref_ids[0], target] + order[:top]):
            im = gal.get(i).convert("RGB")
            im.thumbnail((435, 300))                             # whole image on one canvas size, so the rows line up
            canvas = Image.new("RGB", (435, 300), "white")
            canvas.paste(im, ((435 - im.width) // 2, (300 - im.height) // 2))
            ax.imshow(canvas)
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set(visible=True, color=AQUA if i == target else "#cccccc", linewidth=3 if i == target else 0.6)
        axes[row][0].spines[:].set(color=INK, linewidth=1.5)
    for ax, t in zip(axes[-1], ["Reference", "Target"] + [f"Rank {k}" for k in range(1, top + 1)]):
        ax.set_xlabel(t, labelpad=3)
    save(fig, "examples")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    feedback()
    cascade()
    examples()
