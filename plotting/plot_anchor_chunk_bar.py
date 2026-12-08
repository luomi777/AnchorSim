"""Main result, bar chart: anchor chunks as the vision channel.

Vision = whole <|anchor_start|> ... <|anchor_end|> chunks; text = everything
else, with <think>/</think>/<answer> as the only structural tokens kept
fixed. Bars: full / drop / cross / shuffled for each channel, mean ± s.e.m.

Input : outputs/anchor_chunk.jsonl
Output: assets/figs/anchor_chunk_bar.{png,pdf}
"""
import numpy as np
import matplotlib.pyplot as plt

from plot_utils import (RESULTS, TXT_EDGE, TXT_FILL, VIS_EDGE, VIS_FILL,
                        gather, load_results, mean_sem, save)

CONDITIONS = ["full", "drop", "cross", "shuffled"]
VIS_KEY = {"full": "lp_full", "drop": "vis_ablated",
           "cross": "vis_cross", "shuffled": "vis_shuffled"}
TXT_KEY = {"full": "lp_full", "drop": "txt_drop",
           "cross": "txt_cross", "shuffled": "txt_shuf"}


def main():
    src = load_results(RESULTS["anchor_chunk"])
    common = sorted(src.keys())
    print(f"samples: {len(common)}")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(CONDITIONS)); w = 0.38
    v_means, v_sems, t_means, t_sems = [], [], [], []
    for c in CONDITIONS:
        m, s = mean_sem(gather(src, common, VIS_KEY[c]))
        v_means.append(m); v_sems.append(s)
        m, s = mean_sem(gather(src, common, TXT_KEY[c]))
        t_means.append(m); t_sems.append(s)

    ax.bar(x - w / 2, v_means, w, yerr=v_sems, capsize=4,
           color=VIS_FILL, edgecolor=VIS_EDGE, linewidth=1.2,
           label="Vision (anchor-bracketed chunks)",
           error_kw=dict(ecolor=VIS_EDGE, lw=1.2))
    ax.bar(x + w / 2, t_means, w, yerr=t_sems, capsize=4,
           color=TXT_FILL, edgecolor=TXT_EDGE, linewidth=1.2,
           label="Text content (think/answer fixed)",
           error_kw=dict(ecolor=TXT_EDGE, lw=1.2))

    for xi, (vm, tm) in enumerate(zip(v_means, t_means)):
        ax.text(xi - w / 2, vm + 0.08, f"{vm:.2f}",
                ha="center", va="bottom", fontsize=11, color=VIS_EDGE,
                fontweight="bold")
        ax.text(xi + w / 2, tm + 0.08, f"{tm:.2f}",
                ha="center", va="bottom", fontsize=11, color=TXT_EDGE,
                fontweight="bold")

    ax.set_xticks(x); ax.set_xticklabels(CONDITIONS, fontsize=13)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_ylabel("Mean log-prob of model's answer span", fontsize=13)
    ax.set_title(f"Anchor chunks as vision channel — {len(common)} trajectories",
                 fontsize=14, fontweight="bold", pad=10)
    ax.axhline(v_means[0], color=VIS_EDGE, ls=":", alpha=0.5, lw=1)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    leg = ax.legend(fontsize=12, loc="lower left", frameon=True, edgecolor="grey")
    leg.get_frame().set_alpha(0.95)

    plt.tight_layout()
    save(plt, "anchor_chunk_bar")


if __name__ == "__main__":
    main()
