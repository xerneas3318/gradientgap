"""Render README figures (light and dark). Numbers from results/summary.md and WRITEUP.md."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
MODELS = ["Haiku 5.5", "Sonnet 5.5", "Opus 5.5", "Fable 5.2"]
THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781",
                  grid="#e1e0d9", axis="#c3c2b7", s1="#2a78d6", s2="#eb6834"),
    "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", muted="#898781",
                 grid="#2c2c2a", axis="#383835", s1="#3987e5", s2="#d95926"),
}


def base(t, w=6.4, h=3.4):
    fig, ax = plt.subplots(figsize=(w, h), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.tick_params(colors=t["muted"], length=0, labelsize=9)
    ax.yaxis.grid(True, color=t["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def title(fig, t, text, sub):
    fig.text(0.02, 0.96, text, color=t["ink"], fontsize=11, fontweight="bold", va="top")
    fig.text(0.02, 0.885, sub, color=t["ink2"], fontsize=8.5, va="top")


def legend(ax, t):
    lg = ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 1.02), ncol=2)
    for txt in lg.get_texts():
        txt.set_color(t["ink2"])


def bars(ax, t, xs, vals, color, labels, width):
    b = ax.bar(xs, vals, width, color=color, edgecolor=t["surface"], linewidth=1.5)
    for rect, lab in zip(b, labels):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.6, lab,
                ha="center", va="bottom", fontsize=8, color=t["ink2"])
    return b


def gap(t, mode):
    fig, ax = base(t)
    hand, trained = [14, 14, 14, 14], [1, 0, 3, 6]
    x = range(len(MODELS))
    w = 0.36
    b1 = bars(ax, t, [i - w / 2 - 0.01 for i in x], hand, t["s1"], ["14"] * 4, w)
    b2 = bars(ax, t, [i + w / 2 + 0.01 for i in x], trained, t["s2"], [str(v) for v in trained], w)
    b1.set_label("Hand-built weights")
    b2.set_label("Gradient-trained weights")
    ax.set_xticks(list(x))
    ax.set_xticklabels(MODELS, color=t["ink2"])
    ax.set_ylim(0, 17)
    ax.set_yticks([0, 7, 14])
    ax.set_ylabel("exact passes (of 14)", color=t["muted"], fontsize=8.5)
    legend(ax, t)
    title(fig, t, "Same 14 functions, different author of the weights",
          "Exact pass on matched pairs. No tools, one sample per task.")
    fig.subplots_adjust(top=0.74, bottom=0.12, left=0.09, right=0.98)
    fig.savefig(os.path.join(OUT, f"gap-{mode}.png"), facecolor=t["surface"])
    plt.close(fig)


def accuracy(t, mode):
    fig, ax = base(t)
    acc = [67, 65, 88, 96]
    x = range(len(MODELS))
    bars(ax, t, list(x), acc, t["s2"], [f"{v}%" for v in acc], 0.5)
    ax.axhline(63, color=t["ink2"], linestyle=(0, (4, 3)), linewidth=1)
    ax.set_xticks(list(x))
    ax.set_xticklabels(MODELS, color=t["ink2"])
    ax.set_ylim(50, 102)
    ax.set_yticks([50, 75, 100])
    ax.set_yticklabels(["50%", "75%", "100%"])
    title(fig, t, "Truth-table accuracy on gradient-trained networks",
          "Mean over 14 trained nets. Dashed line: constant-answer baseline, 63%. Axis starts at 50%.")
    fig.subplots_adjust(top=0.78, bottom=0.12, left=0.09, right=0.98)
    fig.savefig(os.path.join(OUT, f"accuracy-{mode}.png"), facecolor=t["surface"])
    plt.close(fig)


def sparsity(t, mode):
    fig, ax = base(t)
    names = ["Dense", "L1 regularized", "L1, then pruned"]
    rate = [2 / 16 * 100, 10 / 12 * 100, 12 / 16 * 100]
    labs = ["2/16", "10/12", "12/16"]
    bars(ax, t, list(range(3)), rate, t["s1"], labs, 0.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(names, color=t["ink2"])
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 50, 100])
    ax.set_yticklabels(["0%", "50%", "100%"])
    title(fig, t, "Sparsity restores readability",
          "Same 4 functions trained three ways, exact pass pooled across 4 models.")
    fig.subplots_adjust(top=0.78, bottom=0.12, left=0.09, right=0.98)
    fig.savefig(os.path.join(OUT, f"sparsity-{mode}.png"), facecolor=t["surface"])
    plt.close(fig)


def calibration(t, mode):
    fig, ax = base(t)
    ok, bad = [94, 96, 94, 94], [9, 20, 57, 64]
    x = range(len(MODELS))
    w = 0.36
    b1 = bars(ax, t, [i - w / 2 - 0.01 for i in x], ok, t["s1"], [str(v) for v in ok], w)
    b2 = bars(ax, t, [i + w / 2 + 0.01 for i in x], bad, t["s2"], [str(v) for v in bad], w)
    b1.set_label("Answer correct")
    b2.set_label("Answer wrong")
    ax.set_xticks(list(x))
    ax.set_xticklabels(MODELS, color=t["ink2"])
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("mean confidence (0 to 100)", color=t["muted"], fontsize=8.5)
    legend(ax, t)
    title(fig, t, "Stronger models stay confident when wrong",
          "Mean self-reported confidence by outcome. Failures are almost all on trained networks.")
    fig.subplots_adjust(top=0.74, bottom=0.12, left=0.09, right=0.98)
    fig.savefig(os.path.join(OUT, f"calibration-{mode}.png"), facecolor=t["surface"])
    plt.close(fig)


if __name__ == "__main__":
    for mode, t in THEMES.items():
        gap(t, mode)
        accuracy(t, mode)
        sparsity(t, mode)
        calibration(t, mode)
