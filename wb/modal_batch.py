"""Run the no-tool weight-reading tasks on open-weight models with vLLM on Modal.

usage:
  modal run wb/modal_batch.py --model qwen3-30b-thinking [--limit 3]
then grade locally:
  python3 -m wb.modal_batch_grade

All prompts go through one batched llm.chat call. Raw outputs land in
runs_open/<model>/<task_id>.txt.
"""
import json
import os

import modal

SYSTEM = "You are a careful expert. You have no tools and cannot run code. Reason step by step, then give the final answer in the requested JSON block."

TASK_FILES = ["data/tasks.jsonl", "data/tasks_trained2_regen_hand.jsonl", "data/tasks_trained2_s23_hand.jsonl",
              "data/tasks_twins.jsonl", "data/tasks_trained_matched.jsonl", "data/tasks_nearinit.jsonl"]

# short name -> (hf repo, sampling params, extra chat kwargs, gpus per container, n containers)
# prompts are split into chunks, one container per chunk, so long reasoning traces don't starve the KV cache
# account limit is 10 GPUs total across apps, so max_containers caps each app at 4 GPUs
MODELS = {
    "gpt-oss-120b": ("openai/gpt-oss-120b", dict(temperature=1.0, top_p=1.0, max_tokens=32768),
                     dict(chat_template_kwargs={"reasoning_effort": "high"}), 2, 1),
    # high effort ran past 32k tokens on about half the twin/trained prompts, so those get a medium effort rerun
    "gpt-oss-120b-medium": ("openai/gpt-oss-120b", dict(temperature=1.0, top_p=1.0, max_tokens=32768),
                            dict(chat_template_kwargs={"reasoning_effort": "medium"}), 2, 1),
    # 64k output cap (context is 131072) so high effort has room to finish; truncation is logged in _meta.jsonl
    "gpt-oss-120b-med64k": ("openai/gpt-oss-120b", dict(temperature=1.0, top_p=1.0, max_tokens=65536),
                            dict(chat_template_kwargs={"reasoning_effort": "medium"}), 2, 1),
    "gpt-oss-120b-high64k": ("openai/gpt-oss-120b", dict(temperature=1.0, top_p=1.0, max_tokens=65536),
                             dict(chat_template_kwargs={"reasoning_effort": "high"}), 2, 1),
    "gpt-oss-20b-medium": ("openai/gpt-oss-20b", dict(temperature=1.0, top_p=1.0, max_tokens=65536),
                           dict(chat_template_kwargs={"reasoning_effort": "medium"}), 1, 1),
    "gpt-oss-20b-high": ("openai/gpt-oss-20b", dict(temperature=1.0, top_p=1.0, max_tokens=65536),
                         dict(chat_template_kwargs={"reasoning_effort": "high"}), 1, 1),
    "qwen3-30b-thinking": ("Qwen/Qwen3-30B-A3B-Thinking-2507",
                           dict(temperature=0.6, top_p=0.95, top_k=20, max_tokens=32768), {}, 1, 4),
    "qwen3-30b-instruct": ("Qwen/Qwen3-30B-A3B-Instruct-2507", dict(temperature=0.0, max_tokens=16384), {}, 1, 1),
}

GPU = "H100"
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("vllm==0.11.0", "transformers==4.57.1", "huggingface_hub[hf_transfer]<1.0")
         .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache/hf", "VLLM_CACHE_ROOT": "/cache/vllm"}))
vol = modal.Volume.from_name("wb-hf-cache", create_if_missing=True)
app = modal.App("wb-open-models", image=image)


def _generate(repo, prompts, sampling, chat_kwargs, tp, idx):
    import time
    from vllm import LLM, SamplingParams
    t0 = time.time()
    # room for the longest prompt (~6k tokens) on top of max_tokens
    max_len = max(40960, sampling["max_tokens"] + 8192)
    llm = LLM(model=repo, max_model_len=max_len, gpu_memory_utilization=0.92, trust_remote_code=True,
              tensor_parallel_size=tp)
    vol.commit()
    t1 = time.time()
    convs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}] for p in prompts]
    outs = llm.chat(convs, SamplingParams(**sampling), use_tqdm=False, **chat_kwargs)
    texts = [o.outputs[0].text for o in outs]
    ntok = [len(o.outputs[0].token_ids) for o in outs]
    finish = [o.outputs[0].finish_reason for o in outs]
    return {"idx": idx, "texts": texts, "ntok": ntok, "finish": finish, "load_s": t1 - t0, "gen_s": time.time() - t1}


@app.function(gpu=GPU, volumes={"/cache": vol}, timeout=5400, max_containers=4)
def generate(repo, prompts, sampling, chat_kwargs, tp, idx):
    return _generate(repo, prompts, sampling, chat_kwargs, tp, idx)


@app.function(gpu=f"{GPU}:2", volumes={"/cache": vol}, timeout=5400, max_containers=2)
def generate2(repo, prompts, sampling, chat_kwargs, tp, idx):
    return _generate(repo, prompts, sampling, chat_kwargs, tp, idx)


@app.local_entrypoint()
def main(model: str, limit: int = 0, files: str = "", chunks: int = 0):
    repo, sampling, chat_kwargs, ngpu, nchunk = MODELS[model]
    nchunk = chunks or nchunk
    tasks = [json.loads(l) for f in (files.split(",") if files else TASK_FILES) for l in open(f)]
    outdir = os.path.join("runs_open", model)
    os.makedirs(outdir, exist_ok=True)
    tasks = [t for t in tasks if not os.path.exists(os.path.join(outdir, t["id"] + ".txt"))]
    if limit:
        tasks = tasks[:limit]
    print(f"{model}: {len(tasks)} prompts")
    if not tasks:
        return
    chunks = [tasks[i::nchunk] for i in range(nchunk) if tasks[i::nchunk]]
    fn = generate2 if ngpu == 2 else generate
    args = [(repo, [t["prompt"] for t in c], sampling, chat_kwargs, ngpu, i) for i, c in enumerate(chunks)]
    for r in fn.starmap(args, order_outputs=False, return_exceptions=True):
        if isinstance(r, BaseException) or not isinstance(r, dict):
            print("chunk failed:", repr(r)[:300])
            continue
        c = chunks[r["idx"]]
        for t, text in zip(c, r["texts"]):
            open(os.path.join(outdir, t["id"] + ".txt"), "w").write(text)
        meta = {"model": model, "repo": repo, "sampling": sampling, "chat_kwargs": chat_kwargs, "gpu": f"{GPU}:{ngpu}",
                "chunk": r["idx"], "n": len(c), "load_s": r["load_s"], "gen_s": r["gen_s"],
                "ntok": dict(zip([t["id"] for t in c], r["ntok"])),
                "finish": dict(zip([t["id"] for t in c], r.get("finish", [])))}
        open(os.path.join(outdir, "_meta.jsonl"), "a").write(json.dumps(meta) + "\n")
        print(f"chunk {r['idx']} done: load {r['load_s']:.0f}s gen {r['gen_s']:.0f}s, max tokens out {max(r['ntok'])}, "
              f"truncated {sum(f == 'length' for f in r.get('finish', []))}/{len(c)}")
