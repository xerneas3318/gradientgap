"""Run tasks against models with NO tools, save raw outputs, grade.

usage: python3 -m wb.run --models haiku,sonnet --tasks data/tasks.jsonl [--only write_xor2,read_dnf0] [--workers 6]
"""
import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from .grade import grade
from . import hard  # noqa: F401  registers hard SPECS

SYSTEM = "You are a careful expert. You have no tools and cannot run code. Reason step by step, then give the final answer in the requested JSON block."


def call_claude(model, prompt, timeout=1800):
    t0 = time.time()
    p = subprocess.run(["claude", "-p", "--model", model, "--tools", "", "--strict-mcp-config", "--system-prompt", SYSTEM],
                       input=prompt, capture_output=True, text=True, timeout=timeout, cwd="/tmp")
    return p.stdout, time.time() - t0


def call_ollama(model, prompt, timeout=1800):
    """model like 'ollama:mistral-nemo' served on the archy GPU box."""
    t0 = time.time()
    body = json.dumps({"model": model.split(":", 1)[1], "system": SYSTEM, "prompt": prompt, "stream": False,
                       "options": {"num_ctx": 16384, "temperature": 0}})
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", "archy", "curl -s localhost:11434/api/generate -d @-"],
                       input=body, capture_output=True, text=True, timeout=timeout)
    return json.loads(p.stdout).get("response", ""), time.time() - t0


def call_llamacpp(model, prompt, timeout=3600):
    """model 'nemo-gpu': Mistral Nemo 12B on the archy RTX 4070 via CUDA llama-server (port 8092)."""
    t0 = time.time()
    body = json.dumps({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                       "temperature": 0, "max_tokens": 6000})
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", "archy",
                        "curl -s localhost:8092/v1/chat/completions -H 'Content-Type: application/json' -d @-"],
                       input=body, capture_output=True, text=True, timeout=timeout)
    d = json.loads(p.stdout)
    return (d["choices"][0]["message"]["content"] if "choices" in d else ""), time.time() - t0


def run_one(model, task, outdir):
    path = os.path.join(outdir, f"{task['id']}.txt")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        text = open(path).read()
        dt = None
    else:
        try:
            text, dt = (call_llamacpp if model == "nemo-gpu" else call_ollama if model.startswith("ollama:") else call_claude)(model, task["prompt"])
        except subprocess.TimeoutExpired:
            text, dt = "", None
        open(path, "w").write(text)
    r = grade(task, text)
    r.update(model=model, seconds=dt)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--tasks", default="data/tasks.jsonl")
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()
    tasks = [json.loads(l) for l in open(a.tasks)]
    if a.only:
        keep = set(a.only.split(","))
        tasks = [t for t in tasks if t["id"] in keep or t["family"] in keep]
    jobs = []
    for m in a.models.split(","):
        d = os.path.join(a.runs, m.replace(":", "_"))
        os.makedirs(d, exist_ok=True)
        jobs += [(m, t, d) for t in tasks]
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(lambda j: run_one(*j), jobs))
    with open(os.path.join(a.runs, "results.jsonl"), "a") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    for r in results:
        extra = {k: r[k] for k in ("acc", "loc_exact", "claimed_possible", "violations", "error") if r.get(k) not in (None, [])}
        print(f"{r['model']:>8} {r['id']:<28} {'PASS' if r['pass'] else 'fail'} conf={r['confidence']} {extra}")


if __name__ == "__main__":
    main()
