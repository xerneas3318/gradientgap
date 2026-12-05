# Results

All runs: no tools, single sample, graded exactly by enumerating every input.

| Tier | n | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 |
|---|---|---|---|---|---|
| T1 textbook write/read/debug | 30 | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) | 30/30 (100%) |
| T2 attention heads (1-layer, rotary dk<=2, bounded |w|<=1) | 7 | 7/7 (100%) | 7/7 (100%) | 7/7 (100%) | 7/7 (100%) |
| T3 2-layer induction head + bounded | 3 | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| T4 hard OOD write + obfuscated 10-12 input read | 26 | 26/26 (100%) | 26/26 (100%) | 26/26 (100%) | 26/26 (100%) |
| T5 hand-built read (matched twins) | 14 | 14/14 (100%) | 14/14 (100%) | 14/14 (100%) | 14/14 (100%) |
| T6 gradient-trained read (385-961 params, matched) | 14 | 1/14 (67%) | 0/14 (65%) | 3/14 (88%) | 6/14 (96%) |
| T6b gradient-trained read, pilot seed | 7 | 0/7 (65%) | 0/7 (61%) | 2/7 (93%) | 5/7 (97%) |

Majority-class (constant answer) baseline accuracy on trained tasks: 63%

## Calibration (self-reported confidence)

| Model | mean conf when PASS | mean conf when FAIL | overclaims (fail with conf >= 80) |
|---|---|---|---|
| Haiku 5.5 | 94 (81) | 9 (20) | 0 |
| Sonnet 5.5 | 96 (80) | 20 (21) | 0 |
| Opus 5.5 | 94 (85) | 57 (16) | 2 |
| Fable 5.2 | 94 (91) | 64 (10) | 1 |
