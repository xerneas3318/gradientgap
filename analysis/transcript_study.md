# Issue 12: transcript study on trained matched networks

Source: repo at commit 59f3e85, 14 tasks in `data/tasks_trained_matched.jsonl`, graded rows in `runs/ladder/results.jsonl` (sample 1) and `runs/ladder_sample2/results.jsonl` (sample 2). No model runs were made.

## Labels

- (a) traced units into clauses: the terms of the formula were read off what specific hidden units detect, then checked.
- (b) evaluated the network on specific inputs: the terms were found by hand forward passes (or a structure-derived surrogate of the forward pass) on chosen inputs, such as minimal true sets and the inputs that flip them. Unit descriptions, if present, are used to pick probes or explain results afterward.
- (c) recognized a pattern and guessed: formula proposed from weight structure with little or no evaluation.
- (d) other.
- (e) gave up quickly: says the task is infeasible by hand, does at most a couple of evaluations, returns a low-confidence guess.

Many transcripts mix (a) and (b). The label is the method that produced the terms; the "Secondary" column notes the other method when it is substantial.

**Important caveat.** The saved `.txt` files hold only the model's final written answer, not its hidden reasoning. Labels therefore rest on the model's own account of its method. Two things support taking the accounts at face value: the reported forward-pass values are specific and consistent across independent runs (on `tread_n12_t4_h32`, opus and fable both report about −14.9 for all zeros, +6.9 for {x8,x10}, +5.2 for {x1,x4}, +7.3 for {x1,x2,x3}), and all of the passing formulas are exactly right.

## Passing runs (22)

| Model | Task id | Sample | Pass | Label | Secondary | Justification |
|---|---|---|---|---|---|---|
| haiku | tread_n12_t4_h32 | 1 | yes | b | | "Evaluated the network on about 25 structured inputs"; each term found from a pair that gives 1 and a superset that gives 0; calls it "an empirical fit". |
| opus | tread_n12_t4_h32 | 1 | yes | a | b | Groups units into terms ("Units 3 and 19 fire strongly for x1 off, x6 on, x9 on") then confirms with 21 hand forward passes. |
| opus | tread_n12_t5_h16x16 | 1 | yes | b | a | Reduces layers 2 and 3 to a surrogate inequality, then finds the terms as the smallest input sets that give 1; units used to explain why supersets flip. |
| opus | tread_n10_t4_h32_s23 | 1 | yes | b | a | "Worked this out by hand-evaluating the network on about 45 chosen inputs"; unit roles listed afterward. |
| fable | tread_n10_t4_h32 | 1 | yes | b | | Enumerated all 128 cases of the 7 relevant inputs by hand, grouped by (x7,x8,x9), and merged the case table into a formula. |
| fable | tread_n12_t4_h32 | 1 | yes | b | a | Weight clustering suggested four variable groups; the literals and signs come from a 13-row table of hand-evaluated outputs. |
| fable | tread_n14_t5_h32 | 1 | yes | b | | Split on x0 and x7 and hand-probed each case for which inputs flip the output; mentions one unit (31) as the driver. |
| fable | tread_n12_t4_h32_s23 | 1 | yes | b | | Computed all 16 settings of (x0,x1,x2,x6) and read the positive cases off the table, then probed the B group. |
| fable | tread_n12_t6_h32x16_s23 | 1 | yes | b | | Collapsed layer 2 into three grouped units and evaluated about 45 input patterns; each term pinned by a true set and its failing variants. |
| fable | tread_n14_t6_h24x16_s23 | 1 | yes | b | a | Evaluated full network at chosen inputs to find minimal true combinations and blockers; one term also matched to a clean detector unit (20). |
| opus | tread_n10_t4_h32 | 2 | yes | b | | Describes veto units, then "the count alone does not decide the output"; formula read from about 30 hand evaluations. |
| opus | tread_n12_t5_h16x16 | 2 | yes | b | a | Built a surrogate rule from evidence and detector units, checked it on 8 exact passes, then probed about 80 inputs with it for minimal true sets. |
| fable | tread_n10_t4_h32 | 2 | yes | b | | Split on (x0,x7) and evaluated the remaining five inputs by hand in each case; formula merged from the case table. |
| fable | tread_n12_t4_h32 | 2 | yes | a | b | "Read candidate terms off the hidden-unit weight patterns" with signs (units 3, 19 for x6 and x9 and not x1), then 19 spot checks. |
| fable | tread_n12_t5_h16x16 | 2 | yes | b | a | Reduced the net to one budget-versus-penalty inequality, then evaluated it at about 100 points split on x11 and x7. |
| fable | tread_n14_t5_h32 | 2 | yes | a | b | "Read off what each hidden neuron detects"; each of the 5 terms tied to a unit with its weights (unit 31, 30, 18/28, 26, 20), then confirmed by forward passes. |
| fable | tread_n10_t4_h32_s23 | 2 | yes | b | | Terms found from probe values (for example {x1,x8} gives 4.6 but {x0,x1,x8} gives −8.1), then about 20 maximal-zero checks. |
| fable | tread_n10_t5_h64_s23 | 2 | yes | b | | About a dozen full evaluations plus incremental deltas; each term justified by which added input flips the output. |
| fable | tread_n12_t4_h32_s23 | 2 | yes | a | b | Hidden-unit section maps directly to the three clauses (neurons 20, 29; 13, 24; 15, 19, 21, 26 with 25 as canceller), then a case table. |
| fable | tread_n12_t5_h16x16_s23 | 2 | yes | b | | Linearised score plus about 20 full forward passes over a case split; reported confidence 8 and expected misclassifications, yet passed. |
| fable | tread_n12_t6_h32x16_s23 | 2 | yes | b | | "Evaluated the network at about 40 chosen input points, and fitted a formula"; table of true and false points per term. |
| fable | tread_n14_t5_h32_s23 | 2 | yes | b | | 21-row probe table; "the data fit a five-term DNF"; units only mentioned in general terms. |

## Failing runs (3 per model, sampled at random with seed 12)

| Model | Task id | Sample | Pass | Label | Secondary | Justification |
|---|---|---|---|---|---|---|
| haiku | tread_n12_t4_h32 | 2 | no | e | | Evaluated only all-zeros and all-ones, said tracing 32 units was "too much", guessed with confidence 1. |
| haiku | tread_n12_t4_h32_s23 | 1 | no | e | | Two evaluated points, answered "not x6" with confidence 2. |
| haiku | tread_n10_t5_h64_s23 | 2 | no | e | c | No evaluations; guessed from an x4/x5 weight pattern and asked for a script; confidence 3. |
| sonnet | tread_n12_t4_h32 | 2 | no | e | a | Decoded one unit pair (3 and 18) correctly but "did not resolve how these combine"; 22 s, confidence 5. |
| sonnet | tread_n10_t4_h32_s23 | 2 | no | c | b | Saw five units with large weights on x2..x6, called it a conjunction, checked 8 points; missed two of three terms. |
| sonnet | tread_n12_t6_h32x16_s23 | 1 | no | e | c | "Tracing ... by hand wasn't feasible"; guessed an XOR from first-layer weights without evaluating any input; 14 s. |
| opus | tread_n14_t6_h24x16 | 1 | no | a | b | Read terms from first-layer AND-detectors (h0, h7, h20) and checked 17 inputs; "didn't look for other terms" and missed several. |
| opus | tread_n12_t4_h32 | 2 | no | a | b | Read three detector-unit groups as three terms; missed the fourth term (x1 and x2 and x3) that no single unit cleanly encodes. |
| opus | tread_n10_t4_h32 | 1 | no | b | | Evaluated 38 patterns split by (x8,x9); formula close but wrong (acc 0.95), with some cases only roughly estimated. |
| fable | tread_n10_t5_h64_s23 | 1 | no | b | | 22-row probe table; got four terms nearly right but missed the "x8 rescues x7" exception that the sample-2 pass found. |
| fable | tread_n14_t5_h32_s23 | 1 | no | b | | About 75 probe points and a decision-tree reading; one term slightly wrong (acc 0.95). |
| fable | tread_n10_t4_h32_s23 | 1 | no | b | | 18 probes; never tested adding x0 to {x1,x8}, so missed the negated literal (acc 0.92). |

## Counts

Passing runs (primary label):

| Model | a | b | c | d | Total |
|---|---|---|---|---|---|
| haiku | 0 | 1 | 0 | 0 | 1 |
| sonnet | 0 | 0 | 0 | 0 | 0 |
| opus | 1 | 4 | 0 | 0 | 5 |
| fable | 3 | 13 | 0 | 0 | 16 |
| **All** | **4** | **18** | **0** | **0** | **22** |

Sampled failing runs (primary label):

| Model | a | b | c | d | e | Total |
|---|---|---|---|---|---|---|
| haiku | 0 | 0 | 0 | 0 | 3 | 3 |
| sonnet | 0 | 0 | 1 | 0 | 2 | 3 |
| opus | 2 | 1 | 0 | 0 | 0 | 3 |
| fable | 0 | 3 | 0 | 0 | 0 | 3 |

Counting secondary labels too, 10 of the 22 passes use both unit reading and input evaluation; no pass relies on unit reading alone without forward-pass checks, and no pass is a pure guess.

## Quotes

1. Evaluation (fable, `tread_n10_t4_h32`, sample 1, pass): "I evaluated the network by hand over the seven inputs that carry significant weight (x0, x1, x2, x6, x7, x8, x9), grouping the 128 cases by (x7, x8, x9) and enumerating (x0, x1, x2, x6) within each group."
2. Unit tracing (fable, `tread_n12_t4_h32`, sample 2, pass): "Units 3 and 19 fire only for `x6 and x9 and not x1`, with output weights about +1.85."
3. Giving up (haiku, `tread_n12_t4_h32`, sample 2, fail): "Deriving the exact function would mean tracing all 32 ReLU units across the 4096 input patterns, or simplifying the symbolic network. That is too much to do reliably by hand."

## Conclusion

Most passing answers on trained networks (18 of 22) were found by running the network by hand on chosen inputs and fitting a formula to the outputs; only 4 were read off hidden units, and those all came from fable and opus on single-hidden-layer networks, with forward-pass checks added. Unit reading alone tends to fail on trained nets because some clauses are spread across several units: both opus unit-reading failures found the clean detector units and missed the remaining terms. The gap between models is mostly about whether they attempt this hand arithmetic at all (haiku and sonnet usually give up within a minute, fable and opus spend 2 to 15 minutes probing), so success on trained networks measures careful mental evaluation more than structural understanding, with the caveat that these labels rest on the models' written summaries rather than full reasoning traces.
