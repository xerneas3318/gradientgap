# Headline results (re-graded by `python3 -m wb.reproduce`)

## Table A. Matched pairs, Claude (exact passes, mean accuracy)

| network | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 |
|---|---:|---:|---:|---:|
| Hand-built | 14/14 (100%) | 14/14 (100%) | 14/14 (100%) | 14/14 (100%) |
| Padded twin | 11/14 (98%) | 11/14 (97%) | 14/14 (100%) | 14/14 (100%) |
| Clause-mix twin | 13/14 (100%) | 12/14 (98%) | 14/14 (100%) | 14/14 (100%) |
| Trained, sample 1 | 1/14 (67%) | 0/14 (65%) | 3/14 (88%) | 6/14 (96%) |
| Trained, sample 2 | 0/14 (63%) | 0/14 (66%) | 2/14 (87%) | 10/14 (99%) |

## Table B. Closed GPT models via Codex (6 of the matched functions)

| network | GPT-6-Luna | GPT-6.2-Sol | GPT-6.2-Astra |
|---|---:|---:|---:|
| Padded twin | 6/6 (100%) | 6/6 (100%) | 6/6 (100%) |
| Trained | 0/6 (33%) | 4/6 (99%) | 6/6 (100%) |

## Table C. Larger trained networks (865 to 4,257 parameters)

| model | exact passes |
|---|---:|
| GPT-6.2-Astra | 3/5 (98%) |
| Fable 5.2 | 2/5 (93%) |
| Opus 5.5 | 0/5 (79%) |

## Table D. Multiple choice, near-miss decoys (14 trained nets)

| condition | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | GPT-6-Luna | GPT-6.2-Sol | GPT-6.2-Astra |
|---|---:|---:|---:|---:|---:|---:|
| Pick, network shown | 14/14 | 14/14 | 14/14 | 13/14 | 14/14 | 14/14 |
| Pick, network hidden (control) | 6/14 | 8/14 | 7/14 | not run | not run | not run |
