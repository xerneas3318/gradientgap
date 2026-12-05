"""Render README figures (light and dark).

Numbers come from results/summary.md, runs_twins/results.jsonl and analysis/controls.json.
Run from the repo root: python3 docs/figures/make_figures.py
"""
import json
import os
import statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

OUT = os.path.dirname(os.path.abspath(__file__))
MODELS = ["Haiku 5.5", "Sonnet 5.5", "Opus 5.5", "Fable 5.2"]
# Claude (14 trained nets) plus GPT via Codex (6 of those nets, runs_codex/)
MODELS7 = MODELS + ["GPT-6\nLuna", "GPT-6.2\nSol", "GPT-6.2\nAstra"]
THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781",
                  grid="#e1e0d9", axis="#c3c2b7", s1="#2a78d6", s2="#eb6834", s3="#1baf7a", s4="#eda100"),
    "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", muted="#898781",
                 grid="#2c2c2a", axis="#383835", s1="#3987e5", s2="#d95926", s3="#199e70", s4="#c98500"),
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
    """Four network types for the same functions, every model, percent exact (n differs by model).
    Claude: 14 per arm, trained pooled over 2 samples (28). Open models: 14 (runs_open). GPT via Codex: 6, only the
    padded twin and trained arms were run."""
    N = None
    rows = [  # name, hand, padded, clause mix, trained, trained label
        ("Qwen3-30B\nthinking", 11 / 14, 0 / 14, 0 / 14, 0 / 14, "0/14"),
        ("GPT-OSS\n120B", 13 / 14, 0 / 14, 0 / 14, 0 / 14, "0/14"),
        ("GPT-6\nLuna", N, 6 / 6, N, 0 / 6, "0/6"),
        ("Haiku\n5.5", 14 / 14, 11 / 14, 13 / 14, 1 / 28, "1/28"),
        ("Sonnet\n5.5", 14 / 14, 11 / 14, 12 / 14, 0 / 28, "0/28"),
        ("Opus\n5.5", 14 / 14, 14 / 14, 14 / 14, 5 / 28, "5/28"),
        ("Fable\n5.2", 14 / 14, 14 / 14, 14 / 14, 16 / 28, "16/28"),
        ("GPT-6.2\nSol", N, 6 / 6, N, 4 / 6, "4/6"),
        ("GPT-6.2\nAstra", N, 6 / 6, N, 6 / 6, "6/6"),
    ]
    arms = [("Hand-built", 1, "s1"), ("Hand-built, padded to trained size", 2, "s3"),
            ("Hand-built, two-layer clause mix", 3, "s4"), ("Gradient-trained", 4, "s2")]
    fig, ax = base(t, w=9.6, h=3.9)
    w = 0.2
    for k, (name, col_i, col) in enumerate(arms):
        xs = [i + (k - 1.5) * (w + 0.01) for i in range(len(rows))]
        vals = [r[col_i] for r in rows]
        ax.bar(xs, [100 * v if v is not None else 0 for v in vals], w, color=t[col], edgecolor=t["surface"],
               linewidth=1.0, label=name)
        for x, v, r in zip(xs, vals, rows):
            if v is None:
                ax.text(x, 2, "not run", rotation=90, ha="center", va="bottom", fontsize=6, color=t["muted"])
            elif col == "s2":
                ax.text(x, 100 * v + 2, r[5], ha="center", va="bottom", fontsize=6.5, color=t["ink2"], rotation=0)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], color=t["ink2"], fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 50, 100])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter())
    ax.set_ylabel("exact pass", color=t["muted"], fontsize=8.5)
    lg = ax.legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4)
    for txt in lg.get_texts():
        txt.set_color(t["ink2"])
    title(fig, t, "Same functions, four kinds of network, every model",
          "Exact pass, no tools. Claude: 14 per arm, trained over 2 samples (28). Open models: 14. GPT via Codex: 6 (two arms run).")
    fig.subplots_adjust(top=0.74, bottom=0.14, left=0.07, right=0.99)
    fig.savefig(os.path.join(OUT, f"gap-{mode}.png"), facecolor=t["surface"])
    plt.close(fig)


def accuracy(t, mode):
    fig, ax = base(t, w=7.2)
    acc = [67, 65, 88, 96, 33, 99, 100]
    x = range(len(MODELS7))
    bars(ax, t, list(x), acc, t["s2"], [f"{v}%" for v in acc], 0.5)
    for y, lab in ((63, "constant answer 63%"), (73, "best 2-input rule 73%"), (76, "linear threshold 76%")):
        ax.axhline(y, color=t["ink2"], linestyle=(0, (4, 3)), linewidth=0.8)
    ax.text(4.0, 61.6, "constant 63%", fontsize=7, color=t["ink2"], va="top", ha="center")
    ax.text(4.0, 72.6, "2-input rule 73%", fontsize=7, color=t["ink2"], va="top", ha="center")
    ax.text(4.0, 76.4, "linear threshold 76%", fontsize=7, color=t["ink2"], va="bottom", ha="center")
    ax.set_xticks(list(x))
    ax.set_xticklabels(MODELS7, color=t["ink2"], fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 50, 100])
    ax.set_yticklabels(["0%", "50%", "100%"])
    title(fig, t, "Truth-table accuracy on gradient-trained networks",
          "Claude: mean over 14 trained nets. GPT: 6 of them (Luna's 3 empty answers score 0). Dashed: baselines.")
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
          "The same functions trained three ways (4 dense, 3 L1, 4 pruned), pooled across 4 models.")
    fig.subplots_adjust(top=0.78, bottom=0.12, left=0.09, right=0.98)
    fig.savefig(os.path.join(OUT, f"sparsity-{mode}.png"), facecolor=t["surface"])
    plt.close(fig)


def calibration(t, mode):
    fig, ax = base(t, w=7.2)
    ok, bad = [94, 96, 94, 94, 94, 99, 97], [9, 20, 57, 64, 1, 91, 0]
    x = range(len(MODELS7))
    w = 0.36
    b1 = bars(ax, t, [i - w / 2 - 0.01 for i in x], ok, t["s1"], [str(v) for v in ok], w)
    b2 = bars(ax, t, [i + w / 2 + 0.01 for i in x], bad, t["s2"], [str(v) for v in bad[:-1]] + ["never wrong"], w)
    b1.set_label("Answer correct")
    b2.set_label("Answer wrong")
    ax.set_xticks(list(x))
    ax.set_xticklabels(MODELS7, color=t["ink2"], fontsize=8)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("mean confidence (0 to 100)", color=t["muted"], fontsize=8.5)
    legend(ax, t)
    title(fig, t, "Confidence when right and when wrong",
          "Mean self-reported confidence by outcome. GPT-6.2-Sol is confidently wrong (91); Astra was never wrong.")
    fig.subplots_adjust(top=0.74, bottom=0.12, left=0.09, right=0.98)
    fig.savefig(os.path.join(OUT, f"calibration-{mode}.png"), facecolor=t["surface"])
    plt.close(fig)


def worth(t, mode):
    """Median number of random labeled examples a decision tree needs to match each model's reading."""
    root = os.path.join(OUT, "..", "..")
    se = json.load(open(os.path.join(root, "analysis", "controls.json")))["sample_efficiency"]
    keys = ["haiku", "sonnet", "opus", "claude-fable-5-2"]

    def num(k):
        if isinstance(k, str):
            return 8 if "<" in k else 1024
        return k
    med = [statistics.median(num(v["models"][m]["k_star"]) for v in se.values()) for m in keys]
    # GPT via Codex on 6 of the 14 nets (wb.analysis.k_star on runs_codex accuracies): Luna 8, Sol and Astra 1,024+
    med += [8, 1024, 1024]
    fig, ax = base(t, w=7.2)
    labs = [f"{m:.0f}" for m in med[:3]] + [f"{med[3]:.0f}+", "8 or fewer", "1,024+", "1,024+"]
    b = ax.bar(range(7), med, 0.5, color=t["s1"], edgecolor=t["surface"], linewidth=1.5)
    for rect, lab in zip(b, labs):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() * 1.12, lab, ha="center", va="bottom",
                fontsize=8, color=t["ink2"])
    ax.set_yscale("log")
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(5, 3000)
    ax.set_yticks([10, 100, 1000])
    ax.set_yticklabels(["10", "100", "1,000"])
    ax.set_xticks(range(7))
    ax.set_xticklabels(MODELS7, color=t["ink2"], fontsize=8)
    ax.set_ylabel("labeled examples (log)", color=t["muted"], fontsize=8.5)
    title(fig, t, "What reading the weights is worth",
          "Median random input/output examples a decision tree needs to match each model. Capped at 1,024.")
    fig.subplots_adjust(top=0.78, bottom=0.12, left=0.11, right=0.98)
    fig.savefig(os.path.join(OUT, f"worth-{mode}.png"), facecolor=t["surface"])
    plt.close(fig)


def frontier(t, mode):
    """Padded hand-built twin vs gradient-trained, every model, as percent exact (n differs per model)."""
    rows = [("Qwen3-30B\nthinking", 0 / 14, 0 / 14), ("GPT-OSS\n120B", 0 / 14, 0 / 14),
            ("GPT-6\nLuna", 6 / 6, 0 / 6), ("Haiku\n5.5", 11 / 14, 1 / 28), ("Sonnet\n5.5", 11 / 14, 0 / 28),
            ("Opus\n5.5", 14 / 14, 5 / 28), ("Fable\n5.2", 14 / 14, 16 / 28),
            ("GPT-6.2\nSol", 6 / 6, 4 / 6), ("GPT-6.2\nAstra", 6 / 6, 6 / 6)]
    fig, ax = base(t, w=7.2, h=3.6)
    w = 0.38
    xs = range(len(rows))
    ax.bar([x - w / 2 - 0.01 for x in xs], [100 * r[1] for r in rows], w, color=t["s3"], edgecolor=t["surface"],
           linewidth=1.2, label="Hand-built, padded to trained size")
    b = ax.bar([x + w / 2 + 0.01 for x in xs], [100 * r[2] for r in rows], w, color=t["s2"], edgecolor=t["surface"],
               linewidth=1.2, label="Gradient-trained, same functions")
    for rect, r in zip(b, rows):
        ax.text(rect.get_x() + rect.get_width() / 2, 100 * r[2] + 2, f"{100 * r[2]:.0f}", ha="center", va="bottom",
                fontsize=7.5, color=t["ink2"])
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r[0] for r in rows], color=t["ink2"], fontsize=7.5)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 50, 100])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter())
    lg = ax.legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    for txt in lg.get_texts():
        txt.set_color(t["ink2"])
    title(fig, t, "Every model reads the hand-built twin; only the strongest read trained weights",
          "Exact pass, no tools. Claude: 14 twins, 28 trained (2 samples). GPT via Codex: 6 and 6. Open models: 14 and 14.")
    fig.subplots_adjust(top=0.70, bottom=0.17, left=0.08, right=0.99)
    fig.savefig(os.path.join(OUT, f"frontier-{mode}.png"), facecolor=t["surface"])
    plt.close(fig)


def mcq(t, mode):
    """Pick the true formula from 4 near-miss options vs write it, every model, percent (n differs).
    Pick: 14 trained nets (symmetric near-miss decoys). Hidden: same options, network removed.
    Write: Claude 2 samples (28), GPT via Codex 6, GPT-OSS 14."""
    N = None
    rows = [("GPT-OSS\n120B", 8 / 14, 2 / 14, 0 / 14), ("GPT-6\nLuna", 13 / 14, N, 0 / 6),
            ("Haiku\n5.5", 14 / 14, 6 / 14, 1 / 28), ("Sonnet\n5.5", 14 / 14, 8 / 14, 0 / 28),
            ("Opus\n5.5", 14 / 14, 7 / 14, 5 / 28), ("Fable\n5.2", N, N, 16 / 28),
            ("GPT-6.2\nSol", 14 / 14, N, 4 / 6), ("GPT-6.2\nAstra", 14 / 14, N, 6 / 6)]
    arms = [("Pick from 4, near-miss decoys", 1, "s1"), ("Pick from 4, network hidden (control)", 2, "s4"),
            ("Write the formula", 3, "s2")]
    fig, ax = base(t, w=9.0, h=3.8)
    w = 0.26
    for k, (name, ci, col) in enumerate(arms):
        xs = [i + (k - 1) * (w + 0.01) for i in range(len(rows))]
        vals = [r[ci] for r in rows]
        ax.bar(xs, [100 * v if v is not None else 0 for v in vals], w, color=t[col], edgecolor=t["surface"],
               linewidth=1.0, label=name)
        for x, v in zip(xs, vals):
            if v is None:
                ax.text(x, 2, "not run", rotation=90, ha="center", va="bottom", fontsize=6, color=t["muted"])
            else:
                ax.text(x, 100 * v + 2, f"{100 * v:.0f}", ha="center", va="bottom", fontsize=6.5, color=t["ink2"])
    ax.axhline(25, color=t["muted"], linewidth=0.8, linestyle=(0, (3, 3)))
    ax.text(len(rows) - 0.45, 27, "chance (picking) 25%", color=t["muted"], fontsize=7, ha="right")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], color=t["ink2"], fontsize=8)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 50, 100])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter())
    lg = ax.legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    for txt in lg.get_texts():
        txt.set_color(t["ink2"])
    title(fig, t, "Models recognize the function in trained weights but most cannot write it",
          "Trained nets, exact. Pick: 14 nets. Write: Claude 28 (2 samples), GPT 6, GPT-OSS 14. Fable hit a usage limit.")
    fig.subplots_adjust(top=0.72, bottom=0.14, left=0.07, right=0.99)
    fig.savefig(os.path.join(OUT, f"mcq-{mode}.png"), facecolor=t["surface"])
    plt.close(fig)

if __name__ == "__main__":
    for mode, t in THEMES.items():
        gap(t, mode)
        accuracy(t, mode)
        sparsity(t, mode)
        calibration(t, mode)
        worth(t, mode)
        frontier(t, mode)
        mcq(t, mode)
