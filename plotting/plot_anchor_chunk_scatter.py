"""Main result, per-sample scatter: anchor chunks as the vision channel.

One panel per perturbation (Drop / Cross / Shuffle). Each point is one
trajectory: x = answer log-prob with no perturbation (lp_full),
y = answer log-prob after perturbing the vision channel (blue) or the
reasoning-text channel (purple). Points below y = x mean the perturbation
hurt. Shuffle only uses trajectories with >= 2 vision blocks (with a single
block a permutation is the identity).

Input : outputs/anchor_chunk.jsonl
Output: assets/figs/anchor_chunk_scatter.{png,pdf}
"""
import numpy as np
import matplotlib.pyplot as plt

from plot_utils import RESULTS, load_results, save

SHUFFLE_MIN_BLOCKS = 2
TARGET_N = 100
PANELS = ["Drop", "Cross", "Shuffled"]

VIS_FILL = "#B4D3D9"
TXT_FILL = "#BDA6CE"
VIS_EDGE = "#3B86C0"
TXT_EDGE = "#5A2A8C"
DIAG_COLOR = "#444444"
FIRST_LETTER_COLOR = "#1F4E8C"

COND_ABBR = {
    "Drop":     ("D", "rop"),
    "Cross":    ("C", "ross"),
    "Shuffled": ("S", "huffle"),
}


def load_anchor_chunk(src_path, block_count_key="n_vision_blocks",
                      target_n=TARGET_N):
    """Anchor-chunk jsonl with vis_*/txt_* keys.
    Returns dict[label] = (full, vis, txt) arrays."""
    src = load_results(src_path)
    common = sorted(src.keys(),
                    key=lambda x: (isinstance(x, str), x))[:target_n]
    multihop = [i for i in common
                if (src[i].get(block_count_key) or 0) >= SHUFFLE_MIN_BLOCKS]

    vis_key = {"Drop": "vis_ablated", "Cross": "vis_cross",
               "Shuffled": "vis_shuffled"}
    txt_key = {"Drop": "txt_drop", "Cross": "txt_cross",
               "Shuffled": "txt_shuf"}
    idx_for = {"Drop": common, "Cross": common, "Shuffled": multihop}

    out = {}
    for label in PANELS:
        full, vis, txt = [], [], []
        for i in idx_for[label]:
            f = src[i].get("lp_full")
            a = src[i].get(vis_key[label])
            b = src[i].get(txt_key[label])
            if any(x is None or x != x for x in (f, a, b)):
                continue
            full.append(f); vis.append(a); txt.append(b)
        out[label] = (np.array(full), np.array(vis), np.array(txt))
    return out


def _draw_panel(ax, label, full, vis, txt, show_ylabel):
    fit = {"vision": None, "text": None}
    if len(full):
        all_vals = np.concatenate([full, vis, txt])
        lo, hi = all_vals.min(), all_vals.max()
        pad = 0.05 * (hi - lo + 1e-6)
        lo -= pad
        hi += pad
    else:
        lo, hi = -5.0, 0.0

    ax.plot([lo, hi], [lo, hi], ls="--", color=DIAG_COLOR, lw=1.5,
            alpha=0.6, zorder=1, label="no impact (y=x)")

    ax.scatter(full, vis, s=70, facecolor=VIS_FILL, edgecolor=VIS_EDGE,
               linewidth=0.9, alpha=0.85, zorder=3, label="vision block")
    ax.scatter(full, txt, s=70, facecolor=TXT_FILL, edgecolor=TXT_EDGE,
               linewidth=0.9, alpha=0.85, zorder=3, label="text block")

    if len(full) >= 2:
        xs_line = np.array([lo, hi])
        m_v, b_v = np.polyfit(full, vis, 1)
        m_t, b_t = np.polyfit(full, txt, 1)
        ax.plot(xs_line, m_v * xs_line + b_v, color=VIS_EDGE, lw=3,
                zorder=4, label="vision fit")
        ax.plot(xs_line, m_t * xs_line + b_t, color=TXT_EDGE, lw=3,
                zorder=4, label="text fit")
        fit["vision"] = float(m_v)
        fit["text"] = float(m_t)

    if len(full):
        ax.scatter([full.mean()], [vis.mean()], s=180, marker="X",
                   facecolor=VIS_FILL, edgecolor=VIS_EDGE, linewidth=0.5,
                   zorder=5)
        ax.scatter([full.mean()], [txt.mean()], s=180, marker="X",
                   facecolor=TXT_FILL, edgecolor=TXT_EDGE, linewidth=0.5,
                   zorder=5)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")

    ax.tick_params(axis="both", labelsize=16)
    ax.set_xlabel(r"$\mathrm{lp}_{\mathrm{full}}$", fontsize=18)
    if show_ylabel:
        ax.set_ylabel(r"$\mathrm{lp}_{\mathrm{perturbed}}$", fontsize=18)

    first, rest = COND_ABBR.get(label, (label[:1], label[1:]))
    ax.text(0.5, 1.02, first, transform=ax.transAxes,
            color=FIRST_LETTER_COLOR, fontsize=22, fontweight="bold",
            ha="right", va="bottom")
    ax.text(0.5, 1.02, rest, transform=ax.transAxes,
            color="black", fontsize=22, ha="left", va="bottom")

    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    return fit


def main():
    data = load_anchor_chunk(RESULTS["anchor_chunk"])

    fig, axes = plt.subplots(1, len(PANELS), figsize=(4.6 * len(PANELS), 4.8))
    fits = []
    for i, (ax, label) in enumerate(zip(axes, PANELS)):
        full, vis, txt = data[label]
        print(f"  [{label}] n={len(full)}")
        fit = _draw_panel(ax, label, full, vis, txt, show_ylabel=(i == 0))
        fits.append((label, fit))

    axes[0].legend(loc="upper left", fontsize=12, frameon=True,
                   framealpha=0.9, edgecolor="#888888")

    print("  fit slopes:")
    for label, fit in fits:
        if fit["vision"] is None or fit["text"] is None:
            continue
        print(f"    {label:10s}  vision={fit['vision']:.3f}  "
              f"text={fit['text']:.3f}")

    plt.tight_layout()
    save(plt, "anchor_chunk_scatter")


if __name__ == "__main__":
    main()
