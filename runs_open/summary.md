Pass count per group, mean accuracy in parentheses (no json counts as 0, including replies cut off at max_tokens; truncated rows are flagged in results.jsonl when _meta.jsonl logs finish_reason). Replies ending in a bare unfenced JSON object are graded on that object (flag unfenced in results.jsonl).

| model | textbook | old hand-built | padded twin | distributed twin | trained | nearinit | mcq easy | mcq easy noweights | mcq sym | mcq sym noweights | mcq near | mcq near twin | mcq near noweights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | 29/30 (0.97) | 14/14 (1.00) | 2/14 (0.14) | 0/14 (0.00) | 0/14 (0.00) | 1/16 (0.06) exact 1, in budget 1 | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) |
| gpt-oss-120b-high64k | 0/0 (0.00) | 0/0 (0.00) | 5/14 (0.82) | 5/14 (0.72) | 0/14 (0.09) | 0/0 (0.00) exact 0, in budget 0 | 6/14 (0.43) | 3/14 (0.21) | 8/14 (0.57) | 2/14 (0.14) | 9/14 (0.64) | 9/14 (0.64) | 6/14 (0.43) |
| gpt-oss-120b-med64k | 0/0 (0.00) | 0/0 (0.00) | 0/14 (0.62) | 0/14 (0.44) | 0/14 (0.52) | 0/0 (0.00) exact 0, in budget 0 | 7/14 (0.50) | 1/14 (0.07) | 6/14 (0.43) | 0/14 (0.00) | 7/14 (0.50) | 10/14 (0.71) | 7/14 (0.50) |
| gpt-oss-120b-medium | 29/30 (0.97) | 13/14 (1.00) | 0/14 (0.47) | 0/14 (0.60) | 0/14 (0.51) | 0/16 (0.58) exact 1, in budget 14 | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) |
| gpt-oss-20b-high | 29/30 (0.97) | 0/0 (0.00) | 1/14 (0.19) | 0/14 (0.26) | 0/14 (0.13) | 0/0 (0.00) exact 0, in budget 0 | 8/14 (0.57) | 3/14 (0.21) | 5/14 (0.36) | 0/14 (0.00) | 3/14 (0.21) | 9/14 (0.64) | 5/14 (0.36) |
| gpt-oss-20b-medium | 25/30 (0.83) | 0/0 (0.00) | 0/14 (0.54) | 0/14 (0.58) | 0/14 (0.49) | 0/0 (0.00) exact 0, in budget 0 | 9/14 (0.64) | 3/14 (0.21) | 6/14 (0.43) | 2/14 (0.14) | 8/14 (0.57) | 7/14 (0.50) | 4/14 (0.29) |
| qwen3-30b-instruct | 23/30 (0.86) | 9/14 (0.88) | 0/14 (0.54) | 0/14 (0.62) | 0/14 (0.50) | 0/16 (0.41) exact 0, in budget 8 | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) |
| qwen3-30b-thinking | 28/30 (0.93) | 11/14 (0.99) | 0/14 (0.71) | 0/14 (0.67) | 0/14 (0.37) | 0/16 (0.56) exact 1, in budget 11 | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) | 0/0 (0.00) |
