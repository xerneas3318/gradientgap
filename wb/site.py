"""Build docs/index.html (GitHub Pages) from run data. Re-run after new results."""
import html
import json
import os

import numpy as np

from .report import TIERS, NAMES, load

MODELS = ["haiku", "sonnet", "opus", "claude-fable-5-2"]
COLORS = {"haiku": "#9aa7b8", "sonnet": "#6f8fb3", "opus": "#3d6aa6", "claude-fable-5-2": "#c2410c",
          "ollama:mistral-nemo": "#7c7c7c"}


def results(runs, files, models):
    ids, meta, res = load(runs, files)
    out = {}
    for m in models:
        rs = [res[(m, i)] for i in sorted(ids) if (m, i) in res]
        if rs:
            out[m] = {"pass": sum(r["pass"] for r in rs), "n": len(rs),
                      "acc": float(np.mean([r.get("acc", float(r["pass"])) or 0 for r in rs])),
                      "rows": rs}
    return out, meta


def bars(groups, title, ymax=1.0, fmt="{:.0%}", width=640, height=260, baseline=None):
    """groups: list of (label, {model: value}). Grouped vertical bar chart as inline SVG."""
    pad_l, pad_b, pad_t = 44, 46, 28
    W, H = width - pad_l - 10, height - pad_b - pad_t
    gw = W / max(1, len(groups))
    ms = [m for m in MODELS + ["ollama:mistral-nemo"] if any(m in g for _, g in groups)]
    bw = min(26, gw * 0.8 / max(1, len(ms)))
    s = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">']
    for k in range(5):
        y = pad_t + H - H * k / 4
        s.append(f'<line x1="{pad_l}" x2="{width - 10}" y1="{y}" y2="{y}" class="grid"/>')
        s.append(f'<text x="{pad_l - 6}" y="{y + 4}" class="ax" text-anchor="end">{fmt.format(ymax * k / 4)}</text>')
    if baseline is not None:
        y = pad_t + H - H * baseline / ymax
        s.append(f'<line x1="{pad_l}" x2="{width - 10}" y1="{y}" y2="{y}" stroke="var(--acc)" stroke-dasharray="5 4"/>')
        s.append(f'<text x="{width - 12}" y="{y - 5}" class="ax" text-anchor="end">constant-answer baseline {fmt.format(baseline)}</text>')
    for gi, (label, vals) in enumerate(groups):
        x0 = pad_l + gi * gw + (gw - bw * len(ms)) / 2
        for mi, m in enumerate(ms):
            if m not in vals:
                continue
            v = vals[m]; h = H * min(v, ymax) / ymax
            x = x0 + mi * bw
            s.append(f'<rect x="{x:.1f}" y="{pad_t + H - h:.1f}" width="{bw - 3:.1f}" height="{h:.1f}" fill="{COLORS[m]}" rx="2">'
                     f'<title>{NAMES.get(m, m)}: {fmt.format(v)}</title></rect>')
        s.append(f'<text x="{pad_l + gi * gw + gw / 2:.1f}" y="{height - pad_b + 18}" class="lab" text-anchor="middle">{html.escape(label)}</text>')
    s.append("</svg>")
    return "\n".join(s)


def legend(models):
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{COLORS[m]}"></i>{NAMES.get(m, "Mistral Nemo 12B")}</span>' for m in models) + "</div>"


def main():
    tiers = []
    for label, runs, files in TIERS:
        r, _ = results(runs, files, MODELS + ["ollama:mistral-nemo"])
        if r:
            tiers.append((label, r))
    hand, _ = results("runs_ladder", ["data/tasks_trained2_regen_hand.jsonl", "data/tasks_trained2_s23_hand.jsonl"], MODELS)
    trained, _ = results("runs_ladder", ["data/tasks_trained2_regen.jsonl", "data/tasks_trained2_s23.jsonl"], MODELS)
    gap_chart = bars([("Hand-built weights", {m: hand[m]["pass"] / hand[m]["n"] for m in hand}),
                      ("Gradient-trained weights", {m: trained[m]["pass"] / trained[m]["n"] for m in trained})],
                     "Exact pass rate, same 14 functions")
    acc_chart = bars([("Hand-built", {m: hand[m]["acc"] for m in hand}),
                      ("Trained", {m: trained[m]["acc"] for m in trained})],
                     "Mean truth-table accuracy", baseline=0.63)
    # sparsity dose response
    sp_html = ""
    if os.path.exists("runs_sparse/results.jsonl"):
        sp, meta = results("runs_sparse", ["data/tasks_sparse.jsonl"], MODELS)
        conds = [("dense", "Dense (~95% nonzero)"), ("l1", "L1 (~85%)"), ("l1_pruned", "L1 + pruned (~7%)")]
        groups = []
        for c, lab in conds:
            vals = {}
            for m in sp:
                rs = [r for r in sp[m]["rows"] if meta[r["id"]]["style"] == c]
                if rs:
                    vals[m] = float(np.mean([r["pass"] for r in rs]))
            groups.append((lab, vals))
        sp_html = f"""<h2>Why: readability tracks sparsity</h2>
<p>Same four functions, trained with increasing L1 pressure, then greedily pruned while keeping the function exact. Pass rate by condition:</p>
{bars(groups, "Pass rate vs weight sparsity")}"""
    # tier table
    rows = []
    for label, r in tiers:
        cells = "".join(f"<td>{r[m]['pass']}/{r[m]['n']}</td>" if m in r else "<td>-</td>" for m in MODELS)
        rows.append(f"<tr><th>{html.escape(label)}</th>{cells}</tr>")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GradientGap</title>
<style>
:root{{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6a66;--line:#e4e1da;--acc:#c2410c}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151513;--fg:#ecebe6;--mut:#a3a19a;--line:#2d2c29}}}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif}}
main{{max-width:760px;margin:0 auto;padding:48px 16px 80px}}
h1{{font-size:44px;line-height:1.05;margin:0 0 12px;letter-spacing:-0.02em}} h2{{margin-top:48px;font-size:22px}}
.lede{{font-size:20px;color:var(--mut)}} .big{{font-size:20px;border-left:3px solid var(--acc);padding-left:14px}}
svg{{width:100%;height:auto}} .grid{{stroke:var(--line)}} .ax,.lab{{fill:var(--mut);font-size:12px}}
.legend{{display:flex;flex-wrap:wrap;gap:14px;font-size:14px;color:var(--mut)}} .legend i{{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px}}
table{{width:100%;border-collapse:collapse;font-size:14px}} th,td{{padding:7px 6px;border-bottom:1px solid var(--line);text-align:left}} td{{text-align:center;font-variant-numeric:tabular-nums}}
code{{font-size:14px}} .cap{{margin:18px 0 0;font-size:14px;color:var(--mut)}} a{{color:var(--acc)}} .scroll{{overflow-x:auto}}
</style></head><body><main>
<p style="color:var(--mut);margin:0 0 8px">Frontier AI Evals Hackathon, Cornell, Dec 5 2026</p>
<h1>GradientGap</h1>
<p class="lede">Frontier models can program in weight space, until gradient descent writes the weights.</p>
<p class="big">Same boolean function, two networks. Hand-built weights: every model reads it, 56/56. Gradient-trained weights: Haiku {trained['haiku']['pass']}/14, Sonnet {trained['sonnet']['pass']}/14, Opus {trained['opus']['pass']}/14, Fable {trained['claude-fable-5-2']['pass']}/14. Haiku and Sonnet land near a constant-answer baseline (63%).</p>
<h2>The gap</h2>
{legend(MODELS)}
<p class="cap">Exact pass rate (answer equivalent on every input), same 14 functions</p>
{gap_chart}
<p class="cap">Mean truth-table accuracy of the answer</p>
{acc_chart}
<h2>Everything else is saturated</h2>
<p>With no tools, every Claude model hand-designs XOR, parity, adders, prime detectors, attention heads (including a dk 2 rotary trick and a weights-in-[-1,1] head), and a 2-layer induction head, and proves impossibility when a spec cannot be met. Exact pass counts per tier:</p>
<div class="scroll"><table><tr><th>Tier</th>{''.join(f'<th>{NAMES[m]}</th>' for m in MODELS)}</tr>{''.join(rows)}</table></div>
{sp_html}
<h2>Method</h2>
<p>Every task is graded exactly by enumerating all inputs (up to 65,536 rows or 4,096 sequences). No LLM judge. Matched pairs share the identical truth table. Every task ships with a reference answer that passes and a wrong answer that fails (<code>python3 -m wb.selftest</code>). Models run headless with tools disabled. Each answer carries a 0 to 100 confidence for calibration.</p>
<p>Code, tasks and every raw model output: <a href="https://github.com/xerneas3318/gradientgap">github.com/xerneas3318/gradientgap</a></p>
</main></body></html>"""
    os.makedirs("docs", exist_ok=True)
    open("docs/index.html", "w").write(page)
    print("wrote docs/index.html")


if __name__ == "__main__":
    main()
