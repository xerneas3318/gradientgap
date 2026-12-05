# Big nets (issue #25)

No tools, single sample, exact graders (wb/bignets.py). Pong cells: tasks passed (mean state accuracy).

| Group | n | haiku | sonnet | opus |
|---|---|---|---|---|
| pong hand | 2 | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) |
| pong trained | 2 | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) |
| pong-prior-breaking hand | 2 | 2/2 (100%) | 1/2 (95%) | 2/2 (100%) |
| pong-prior-breaking trained | 2 | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) |
| digits hand | 7 | 7/7 | 7/7 | 7/7 |
| digits trained | 7 | 7/7 | 7/7 | 7/7 |

## Per task

| Task | haiku | sonnet | opus |
|---|---|---|---|
| pong_hand | PASS 1.00 | PASS 1.00 | PASS 1.00 |
| pong_trained | PASS 1.00 | PASS 1.00 | PASS 1.00 |
| pong_dy_hand | PASS 1.00 | PASS 1.00 | PASS 1.00 |
| pong_dy_trained | PASS 1.00 | PASS 1.00 | PASS 1.00 |
| digits_hand_predict1 | PASS | PASS | PASS |
| digits_hand_predict2 | PASS | PASS | PASS |
| digits_hand_unitclass | PASS | PASS | PASS |
| digits_hand_pixel1 | PASS | PASS | PASS |
| digits_hand_pixel2 | PASS | PASS | PASS |
| digits_hand_hidden1 | PASS | PASS | PASS |
| digits_hand_hidden2 | PASS | PASS | PASS |
| digits_trained_predict1 | PASS | PASS | PASS |
| digits_trained_predict2 | PASS | PASS | PASS |
| digits_trained_unitclass | PASS | PASS | PASS |
| digits_trained_pixel1 | PASS | PASS | PASS |
| digits_trained_hidden1 | PASS | PASS | PASS |
| digits_trained_pixel2 | PASS | PASS | PASS |
| digits_trained_hidden2 | PASS | PASS | PASS |
| pong_mirror_hand | PASS 1.00 | fail 0.89 | PASS 1.00 |
| pong_mirror_trained | PASS 1.00 | PASS 1.00 | PASS 1.00 |
| pong_lazy_hand | PASS 1.00 | PASS 1.00 | PASS 1.00 |
| pong_lazy_trained | PASS 1.00 | PASS 1.00 | PASS 1.00 |
