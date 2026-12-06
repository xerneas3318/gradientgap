# Task files

One JSON object per line. Every task has an `id`, a `family` (which grader branch in `wb/grade.py` applies) and a `prompt`. Raw outputs for each file live in the matching `runs/<tier>/` folder.

| file | tasks | family | what it is | runs in |
|---|---:|---|---|---|
| `tasks.jsonl` | 30 | write, read, debug | T1 textbook: write XOR, parity, mux, adders; impossible specs; small reads; one corrupted weight | `runs/textbook/` |
| `tasks_attn.jsonl` | 7 | attn | T2 attention heads | `runs/attn/` |
| `tasks_attn2.jsonl` | 3 | attn, attn2 | T3 two-layer induction head | `runs/attn2/` |
| `tasks_hard.jsonl` | 26 | write, read | T4 hard out-of-distribution writes and obfuscated reads | `runs/hard/` |
| `tasks_trained_matched.jsonl` | 14 | read | the 14 gradient-trained networks of the matched pairs | `runs/ladder/`, `runs/ladder_sample2/` |
| `tasks_trained2_regen_hand.jsonl`, `tasks_trained2_s23_hand.jsonl` | 7 + 7 | read | hand-built networks for the same 14 functions | `runs/ladder/` |
| `tasks_trained2_regen.jsonl`, `tasks_trained2_s23.jsonl` | 7 + 7 | read | the trained networks split by seed (same as `tasks_trained_matched.jsonl`) | `runs/ladder/` |
| `tasks_ladder.jsonl` | 28 | read | hand-built and trained arms together, as run | `runs/ladder/` |
| `tasks_twins.jsonl` | 28 | read | padded and clause-mix hand-built twins | `runs/twins/` |
| `tasks_trained2.jsonl`, `tasks_trained.jsonl` | 7, 12 | read | pilot seeds (earlier generation). `tasks_trained2.jsonl` reuses ids from the matched set but with different functions, so never compare its runs with `runs/ladder/` | `runs/trained2/`, `runs/trained/` |
| `tasks_sparse.jsonl` | 11 | read | L1 and pruned trained networks (sparsity dose-response) | `runs/sparse/` |
| `tasks_xl.jsonl` | 5 | read | larger trained networks (breaking point) | `runs/xl/`, `runs/codex_xl/` |
| `tasks_nearinit.jsonl` | 16 | nearinit | edit random weights within a distance budget | `runs/nearinit/` |
| `tasks_mcq.jsonl`, `tasks_mcq_sym.jsonl`, `tasks_mcq_sym_weights.jsonl`, `tasks_mcq_noweights.jsonl` | 42, 28, 14, 28 | mcq | multiple choice: random and near-miss decoys, with and without the network | `runs/mcq/`, `runs/mcq_sym/`, `runs/mcq_noweights/`, `runs/codex_mcq/` |
| `tasks_variants.jsonl` | 69 | read, read_thresh, support | follow-ups on trained nets: threshold answers, which inputs matter, prompting variants | `runs/var_thresh/`, `runs/var_support/`, `runs/var_prompt/` |
| `tasks_discrim.jsonl` | 14 | discrim | which of two networks was trained (kept for reference; the result was a surface-feature artifact) | `runs/discrim/` |
| `tasks_bignets.jsonl` | 22 | bignet | digits classifier and Pong policies, hand-built and trained | `runs/bignets/` |
| `tasks_codex_core.jsonl` | 12 | read | the 6-function subset run on GPT models through Codex | `runs/codex/` |

`nearinit_references.json` holds stored reference answers used by `wb.selftest`. Tools-mode runs (`runs/tools/`) and repeat runs (`runs/repeat/`) reuse `tasks_trained_matched.jsonl`. `runs/open/` holds open-weight model outputs that are not reported in the README.
