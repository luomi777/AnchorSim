"""Pad-block vision probe vs text-content probe (template tokens fixed),
same trajectories.

Pairs:
  drop      :  drop pad tokens          | drop content words (struct kept)
  cross     :  donor pad hiddens        | donor content words (struct kept)
  shuffled  :  permute own pad hiddens  | shuffle own content words

Input : outputs/vision_pad.jsonl, outputs/text_content.jsonl
Output: assets/figs/pad_vs_text_content_{bar,scatter}.{png,pdf}
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from plot_utils import (RESULTS, TXT_EDGE, TXT_FILL, VIS_EDGE, VIS_FILL,
                        gather, load_results, pairs, save)

VIS_PATH = RESULTS["vision_pad"]
TXT_PATH = RESULTS["text_content"]

CONDITIONS = ["full", "drop", "cross", "shuffled"]
VIS_KEY = {"full": "lp_full", "drop": "lp_ablated",
           "cross": "lp_cross", "shuffled": "lp_shuffled"}
TXT_KEY = {"full": "lp_full", "drop": "lp_content_drop",
           "cross": "lp_content_cross", "shuffled": "lp_content_shuf"}
PERTURB = ["drop", "cross", "shuffled"]

def main():
    v = load_results(VIS_PATH); t = load_results(TXT_PATH)
    common = sorted(set(v) & set(t))
    print(f"common samples: {len(common)}")

    # ---- bar chart ----
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(CONDITIONS)); w = 0.38
    v_means, v_sems, t_means, t_sems = [], [], [], []
    for c in CONDITIONS:
        a = gather(v, common, VIS_KEY[c])
        b = gather(t, common, TXT_KEY[c])
        v_means.append(a.mean()); v_sems.append(a.std(ddof=1) / np.sqrt(len(a)))
        t_means.append(b.mean()); t_sems.append(b.std(ddof=1) / np.sqrt(len(b)))

    ax.bar(x - w / 2, v_means, w, yerr=v_sems, capsize=4,
           color=VIS_FILL, edgecolor=VIS_EDGE, linewidth=1.2,
           label="Vision pads", error_kw=dict(ecolor=VIS_EDGE, lw=1.2))
    ax.bar(x + w / 2, t_means, w, yerr=t_sems, capsize=4,
           color=TXT_FILL, edgecolor=TXT_EDGE, linewidth=1.2,
           label="Text content (template fixed)",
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
    ax.set_title(f"Vision pad blocks vs text content (template fixed) — "
                 f"{len(common)} trajectories",
                 fontsize=14, fontweight="bold", pad=10)
    ax.axhline(v_means[0], color=VIS_EDGE, ls=":", alpha=0.5, lw=1)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    leg = ax.legend(fontsize=12, loc="lower left", frameon=True, edgecolor="grey")
    leg.get_frame().set_alpha(0.95)

    plt.tight_layout()
    save(plt, "pad_vs_text_content_bar")

    # ---- scatter panels ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5),
                             sharex=True, sharey=True)
    for ax, c in zip(axes, PERTURB):
        vx, vy = pairs(v, common, VIS_KEY[c])
        tx, ty = pairs(t, common, TXT_KEY[c])

        ax.scatter(vx, vy, alpha=0.75, s=42, color=VIS_FILL,
                   edgecolors=VIS_EDGE, linewidths=0.8,
                   label=f"Vision (n={len(vx)})", zorder=3)
        ax.scatter(tx, ty, alpha=0.75, s=42, color=TXT_FILL,
                   edgecolors=TXT_EDGE, linewidths=0.8,
                   label=f"Text   (n={len(tx)})", zorder=3)

        all_x = np.concatenate([vx, tx])
        all_y = np.concatenate([vy, ty])
        lo = float(min(all_x.min(), all_y.min())) - 0.3
        hi = float(max(all_x.max(), all_y.max())) + 0.3
        xs = np.linspace(lo, hi, 100)

        sv = stats.linregress(vx, vy)
        st = stats.linregress(tx, ty)
        ax.plot(xs, sv.slope * xs + sv.intercept, color=VIS_EDGE, lw=2.2,
                label=f"Vision  slope={sv.slope:.2f} R²={sv.rvalue**2:.2f}",
                zorder=4)
        ax.plot(xs, st.slope * xs + st.intercept, color=TXT_EDGE, lw=2.2,
                label=f"Text    slope={st.slope:.2f} R²={st.rvalue**2:.2f}",
                zorder=4)
        ax.plot(xs, xs, "--", color="grey", alpha=0.8, lw=1.4,
                label="y = x", zorder=2)

        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("log-prob, full", fontsize=12)
        ax.set_ylabel(f"log-prob, {c}", fontsize=12)
        ax.set_title(c, fontsize=16, fontweight="bold")
        ax.tick_params(axis="both", labelsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)
        leg = ax.legend(fontsize=9, loc="lower right", frameon=True,
                        edgecolor="grey")
        leg.get_frame().set_alpha(0.95)

    fig.suptitle("Per-sample shift from full → perturbed   "
                 "(below y = x ⇒ perturbation hurts; structural template fixed for text)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save(plt, "pad_vs_text_content_scatter")


if __name__ == "__main__":
    main()
