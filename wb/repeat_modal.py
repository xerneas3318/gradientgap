"""Issue #20: repeat runs on Modal to measure sampling noise.

Each model call runs in its own Modal container with the same Claude Code CLI command
as wb.run (no tools, --strict-mcp-config, same system prompt). Outputs are written
locally, graded locally with the exact grader, and are resumable.

Setup (once):
    pip install modal && modal token set --token-id ak-... --token-secret as-...
    modal secret create anthropic ANTHROPIC_API_KEY=sk-ant-...

Run (60 calls: 5 tasks x 3 reps x 4 models):
    modal run -m wb.repeat_modal
    modal run -m wb.repeat_modal --reps 3 --tasks-file data/tasks_trained_matched.jsonl --only all   # all 14 tasks
Then:
    python3 -m wb.consistency
"""
import hashlib
import json
import os
import time

import modal

CLAUDE_CODE_VERSION = os.environ.get("CLAUDE_CODE_VERSION", "latest")
MODELS = "haiku,sonnet,opus,claude-fable-5-2"
# Five matched trained tasks: two per input size where possible, mixing stable passes
# (fable n10_t4, n14_t5), flips (opus n10_t4, n12_t4, n12_t5), and an all-fail control (n12_t6).
DEFAULT_TASKS = "tread_n10_t4_h32,tread_n12_t4_h32,tread_n12_t5_h16x16,tread_n12_t6_h32x16,tread_n14_t5_h32"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "ca-certificates", "gnupg")
    .run_commands(
        "curl -fsSL https://deb.nodesource.com/setup_20.x | bash -",
        "apt-get install -y nodejs",
        f"npm install -g @anthropic-ai/claude-code@{CLAUDE_CODE_VERSION}",
    )
    .pip_install("numpy")
    .add_local_python_source("wb")
)

app = modal.App("gradientgap-repeat", image=image)


@app.function(secrets=[modal.Secret.from_name("anthropic")], timeout=2400, max_containers=12, retries=1)
def call(model: str, prompt: str):
    import subprocess

    from wb.run import SYSTEM

    t0 = time.time()
    try:
        p = subprocess.run(
            ["claude", "-p", "--model", model, "--tools", "", "--strict-mcp-config", "--system-prompt", SYSTEM],
            input=prompt, capture_output=True, text=True, timeout=1800, cwd="/tmp",
        )
        return {"text": p.stdout, "seconds": time.time() - t0, "rc": p.returncode, "stderr": p.stderr[-2000:]}
    except subprocess.TimeoutExpired:
        return {"text": "", "seconds": None, "rc": None, "stderr": "timeout"}


@app.function()
def cli_version():
    import subprocess

    return subprocess.run(["claude", "--version"], capture_output=True, text=True).stdout.strip()


@app.local_entrypoint()
def main(reps: int = 3, models: str = MODELS, only: str = DEFAULT_TASKS,
         tasks_file: str = "data/tasks_trained_matched.jsonl", runs: str = "runs/repeat"):
    from wb.grade import grade
    from wb import hard  # noqa: F401  registers hard SPECS, as in wb.run

    raw = open(tasks_file, "rb").read()
    tasks = {t["id"]: t for t in map(json.loads, raw.decode().splitlines())}
    ids = sorted(tasks) if only == "all" else only.split(",")
    missing = [i for i in ids if i not in tasks]
    assert not missing, f"not in {tasks_file}: {missing}"

    os.makedirs(runs, exist_ok=True)
    meta = {"tasks_file": tasks_file, "sha256": hashlib.sha256(raw).hexdigest(), "ids": ids,
            "models": models.split(","), "reps": reps, "claude_code": cli_version.remote()}
    mpath = os.path.join(runs, "meta.json")
    if os.path.exists(mpath):
        old = json.load(open(mpath))
        assert old["sha256"] == meta["sha256"], "task file changed since earlier reps; compare only identical files"
    json.dump(meta, open(mpath, "w"), indent=1)
    print("Claude Code", meta["claude_code"], "| task file sha256", meta["sha256"][:12])

    jobs = []
    for r in range(1, reps + 1):
        for m in models.split(","):
            d = os.path.join(runs, f"rep{r}", m.replace(":", "_"))
            os.makedirs(d, exist_ok=True)
            for i in ids:
                path = os.path.join(d, f"{i}.txt")
                if not (os.path.exists(path) and os.path.getsize(path) > 0):
                    jobs.append((r, m, i, path))
    print(f"{len(jobs)} calls to make")

    seconds = {}
    outs = call.starmap([(m, tasks[i]["prompt"]) for _, m, i, _ in jobs], return_exceptions=True)
    for (r, m, i, path), out in zip(jobs, outs):
        if isinstance(out, Exception):
            print(f"ERROR rep{r} {m} {i}: {out!r}")
            continue
        if out["rc"] not in (0, None) or not out["text"]:
            print(f"WARN rep{r} {m} {i}: rc={out['rc']} {out['stderr'][-300:]}")
        open(path, "w").write(out["text"])
        seconds[path] = out["seconds"]

    # Grade every rep file present (fresh or from earlier invocations); rewrite results.jsonl.
    rows = []
    for r in range(1, reps + 1):
        for m in models.split(","):
            for i in ids:
                path = os.path.join(runs, f"rep{r}", m.replace(":", "_"), f"{i}.txt")
                if os.path.exists(path) and os.path.getsize(path) > 0:
                    g = grade(tasks[i], open(path).read())
                    g.update(model=m, rep=r, seconds=seconds.get(path))
                    rows.append(g)
    with open(os.path.join(runs, "results.jsonl"), "w") as f:
        for g in rows:
            f.write(json.dumps(g) + "\n")
    for g in rows:
        print(f"rep{g['rep']} {g['model']:>16} {g['id']:<26} {'PASS' if g['pass'] else 'fail'} acc={g.get('acc')}")
