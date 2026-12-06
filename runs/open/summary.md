Pass count per group, mean accuracy in parentheses (no json counts as 0, including replies cut off at max_tokens). Replies ending in a bare unfenced JSON object are graded on that object (flag unfenced in results.jsonl).

| model | textbook | old hand-built | padded twin | distributed twin | trained | nearinit |
|---|---|---|---|---|---|---|
| gpt-oss-120b | 29/30 (0.97) | 14/14 (1.00) | 2/14 (0.14) | 0/14 (0.00) | 0/14 (0.00) | 1/16 (0.06) exact 1, in budget 1 |
| gpt-oss-120b-medium | 29/30 (0.97) | 13/14 (1.00) | 0/14 (0.47) | 0/14 (0.60) | 0/14 (0.51) | 0/16 (0.58) exact 1, in budget 14 |
| qwen3-30b-instruct | 23/30 (0.86) | 9/14 (0.88) | 0/14 (0.54) | 0/14 (0.62) | 0/14 (0.50) | 0/16 (0.41) exact 0, in budget 8 |
| qwen3-30b-thinking | 28/30 (0.93) | 11/14 (0.99) | 0/14 (0.71) | 0/14 (0.67) | 0/14 (0.37) | 0/16 (0.56) exact 1, in budget 11 |
