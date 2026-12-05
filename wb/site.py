"""Build docs/index.html from the README figures (docs/figures/*-light.png / *-dark.png).
Run: python3 docs/figures/make_figures.py && python3 -m wb.site"""
import os

FIGS = [
    ("frontier", "Every model reads the hand-built twin; only the strongest read trained weights",
     "Size-matched hand-built twin vs gradient-trained network for the same functions, seven models, no tools. GPT-6.2-Astra is the first model to read every trained network exactly."),
    ("gap", "Matched pairs and control twins (Claude)",
     "Same 14 functions as hand-built, padded, clause-mix and trained networks. Padded twins match the trained network's size, depth, activation and prompt length."),
    ("mcq", "Recognizing versus producing",
     "Models pick the true formula from four near-miss options on every trained network, but cannot write it. Hiding the network drops the pick rate, so picking uses the weights."),
    ("accuracy", "Truth-table accuracy on trained networks",
     "Haiku and Sonnet sit near baselines that ignore the weights; Fable, GPT-6.2-Sol and GPT-6.2-Astra approach 100 percent."),
    ("worth", "What reading the weights is worth",
     "Labeled examples a decision tree needs to match each model's reading of the weights."),
    ("calibration", "Confidence when right and when wrong",
     "Most models know when they fail; GPT-6.2-Sol is confidently wrong, GPT-6.2-Astra was never wrong."),
    ("sparsity", "Sparsity restores readability",
     "The same functions trained dense, with L1, and L1 then pruned (Claude models)."),
]

TABLE = """<table>
<tr><th>Model</th><th>Hand-built twin</th><th>Gradient-trained</th><th>Pick from 4 (trained)</th></tr>
<tr><td>Qwen3-30B thinking</td><td>0/14</td><td>0/14</td><td>-</td></tr>
<tr><td>GPT-OSS-120B</td><td>0/14</td><td>0/14</td><td>-</td></tr>
<tr><td>GPT-6-Luna</td><td>6/6</td><td>0/6</td><td>-</td></tr>
<tr><td>Haiku 5.5</td><td>11/14</td><td>1/28</td><td>14/14</td></tr>
<tr><td>Sonnet 5.5</td><td>11/14</td><td>0/28</td><td>14/14</td></tr>
<tr><td>Opus 5.5</td><td>14/14</td><td>5/28</td><td>14/14</td></tr>
<tr><td>Fable 5.2</td><td>14/14</td><td>16/28</td><td>-</td></tr>
<tr><td>GPT-6.2-Sol</td><td>6/6</td><td>4/6</td><td>-</td></tr>
<tr><td><b>GPT-6.2-Astra</b></td><td>6/6</td><td><b>6/6</b></td><td>-</td></tr>
</table>"""


def fig(name, head, cap):
    return f"""<h2>{head}</h2>
<picture><source media="(prefers-color-scheme: dark)" srcset="figures/{name}-dark.png">
<img src="figures/{name}-light.png" alt="{head}"></picture>
<p class="cap">{cap}</p>"""


def main():
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GradientGap</title>
<style>
:root{{--bg:#fcfcfb;--fg:#0b0b0b;--mut:#52514e;--line:#e1e0d9;--acc:#eb6834}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1a1a19;--fg:#f0efec;--mut:#c3c2b7;--line:#2c2c2a}}}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif}}
main{{max-width:780px;margin:0 auto;padding:48px 16px 80px}}
h1{{font-size:44px;line-height:1.05;margin:0 0 12px;letter-spacing:-0.02em}} h2{{margin-top:44px;font-size:21px}}
.lede{{font-size:20px;color:var(--mut)}} .big{{font-size:19px;border-left:3px solid var(--acc);padding-left:14px}}
img{{width:100%;height:auto;border-radius:6px}} .cap{{font-size:14px;color:var(--mut);margin-top:6px}}
table{{width:100%;border-collapse:collapse;font-size:14px}} th,td{{padding:7px 6px;border-bottom:1px solid var(--line);text-align:left}}
td:not(:first-child),th:not(:first-child){{text-align:center;font-variant-numeric:tabular-nums}}
a{{color:var(--acc)}} .scroll{{overflow-x:auto}}
</style></head><body><main>
<p style="color:var(--mut);margin:0 0 8px">Frontier AI Evals Hackathon, Cornell, Dec 5 2026</p>
<h1>GradientGap</h1>
<p class="lede">Can a language model read what a neural network computes from its weights alone?</p>
<p class="big">Most models read a network a person built, but not one that training built, even when both compute the identical function and are the same size. Only the strongest close the gap: GPT-6.2-Astra reads 6 of 6 trained networks, Fable 5.2 16 of 28. Models also recognize what they cannot write: they pick the true formula from four options every time.</p>
<h2>Results at a glance</h2>
<div class="scroll">{TABLE}</div>
<p class="cap">Exact passes, no tools, graded by enumerating every input. Claude: 14 twins and 28 trained attempts (2 samples). GPT via the Codex CLI with all tools disabled: 6 and 6. Open models on Modal: 14 and 14.</p>
{''.join(fig(*f) for f in FIGS)}
<h2>Method</h2>
<p>Every task is graded exactly by enumerating all inputs (up to 65,536 rows). No LLM judge. Matched pairs share an identical truth table; control twins match the trained network's size, depth, activation and prompt length. Claude models run headless with zero tools (strict MCP config); GPT models run through Codex in an empty read-only sandbox with web search, apps and browser disabled, and every event is logged (0 tool events across 37 runs).</p>
<p>Code, tasks and every raw model output: <a href="https://github.com/xerneas3318/gradientgap">github.com/xerneas3318/gradientgap</a></p>
</main></body></html>"""
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "index.html")
    open(out, "w").write(page)
    print("wrote docs/index.html")


if __name__ == "__main__":
    main()
