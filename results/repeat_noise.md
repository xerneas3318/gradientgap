# Repeat-run noise (issue #20)

Identical task file `data/tasks_trained_matched.jsonl`; 5 trained matched tasks; samples = 2 earlier runs (`runs_ladder`, `runs_ladder_sample2`) + repeats in `runs_repeat`.

Per-task pass pattern (1 = pass), one character per sample in order s1 s2 r1 r2 r3:

| Task | Haiku | Sonnet | Opus | Fable |
|---|---|---|---|---|
| tread_n10_t4_h32 | `00000` | `00000` | `01011` | `11` |
| tread_n12_t4_h32 | `10000` | `00100` | `10111` | `11` |
| tread_n12_t5_h16x16 | `00000` | `00000` | `11010` | `01` |
| tread_n12_t6_h32x16 | `00000` | `00000` | `00000` | `00` |
| tread_n14_t5_h32 | `00000` | `00000` | `00000` | `11` |

Consistency per model:

| Model | Samples/task | Pass rate | Pairwise agreement | Tasks all-same | Flip tasks | Mean acc SD |
|---|---|---|---|---|---|---|
| Haiku | 5 | 4% | 92% | 4/5 | 1 | 0.097 |
| Sonnet | 5 | 4% | 92% | 4/5 | 1 | 0.087 |
| Opus | 5 | 40% | 68% | 2/5 | 3 | 0.040 |
| Fable | 2 | 70% | 80% | 4/5 | 1 | 0.006 |

Pairwise agreement: for each task, the share of sample pairs with the same pass/fail, averaged over tasks. A model that always passes or always fails scores 100%. Task selection used the two earlier samples, so treat rates as descriptive, not unbiased.
