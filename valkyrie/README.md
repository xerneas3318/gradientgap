# Run on Valkyrie

GradientGap is published on Vals AI's Valkyrie platform as benchmark `gradientgap` (org `xerneas`) with two datasets:

| dataset | tasks | rule |
|---|---|---|
| `gradientgap/noforward` | 56 | agent may inspect the weights with code but must not run the network on inputs |
| `gradientgap/open` | 56 | anything goes, including running the network (ceiling) |

The 56 tasks are the core set: 14 trained (`data/tasks_trained_matched.jsonl`), 14 hand-built matches (`data/tasks_trained2_regen_hand.jsonl`, `data/tasks_trained2_s23_hand.jsonl`) and 28 size-matched twins (`data/tasks_twins.jsonl`). Task IDs are the same IDs used everywhere else in the repo.

## Task layout (Harbor format)

```
<task_id>/
  instruction.md          prompt: read /app/net.json, write {"expr", "confidence"} to /app/answer.json
  task.toml               separate verifier sandbox, artifacts = ["/app/answer.json"]
  environment/Dockerfile  python 3.12 + numpy, net.json copied to /app
  tests/grade.py          stdlib port of wb/grade.py ("read" branch)
  tests/truth.json        hidden truth table (only in the verifier sandbox)
  solution/solve.sh       reference expression (cover of the truth table)
```

Reward is 1 if the expression matches the network on every input, else 0. `accuracy` (fraction of inputs right) is reported too. The verifier never runs in the agent sandbox, so the agent cannot see the truth table.

Note: the `noforward` rule is stated in the instruction only. The platform does not enforce it; check the agent's trajectory if it matters.

## Known limitation: internet access

This GitHub repo is public and holds every task's truth table (`data/*.jsonl`) and our solvers, so an agent with internet access can look answers up. The published datasets (`@1`) leave the agent sandbox on Harbor's default network policy (public), because the agent itself needs to reach its model API and we could not yet test a restricted policy on the platform (the org has no sandbox provider configured).

To lock it down, regenerate with an agent allowlist and push a new version:

```
~/.local/share/uv/tools/valkyrie-cli/bin/python -m wb.to_harbor --agent-allowed-hosts api.anthropic.com
valk dataset push gradientgap/noforward valkyrie/datasets/noforward
```

This adds `network_mode = "allowlist"` and `allowed_hosts` to `[agent]` in each `task.toml` (Harbor network policy, supported on docker, daytona and modal). The list must include whatever host the agent uses for model calls (for example the Valkyrie model gateway); Harbor rejects the trial if the provider cannot enforce the policy. The verifier sandbox needs no network. Until this is in place, treat scores as open-book with respect to the web and check trajectories for lookups of this repo.

## Rerun

```
valk login
valk provider set daytona <secret>        # once per org: a sandbox provider is required
valk run start --agent oracle --benchmark gradientgap --dataset gradientgap/noforward@1   # sanity: should score 1.0
valk run start --agent <agent> --model <model> --benchmark gradientgap --dataset gradientgap/noforward@1
valk run start --agent <agent> --model <model> --benchmark gradientgap --dataset gradientgap/open@1
valk run results <run_id>
```

Add `--task-ids tread_n10_t4_h32,hread_match_n10_t4_h32` for a small run.

## Regenerate and check locally

```
~/.local/share/uv/tools/valkyrie-cli/bin/python -m wb.to_harbor   # needs the valkyrie SDK from the valk CLI
python3 valkyrie/check_local.py                                    # oracle passes, wrong answer fails, agrees with wb.grade
valk dataset check valkyrie/datasets/noforward
valk dataset check valkyrie/datasets/open
valk dataset push gradientgap/noforward valkyrie/datasets/noforward
```
