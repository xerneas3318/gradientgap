"""Trained-vs-built discrimination: two nets, identical function; which one was produced by gradient descent?"""
import json, random, sys

FMT = """You are shown two small neural networks, A and B (format: each layer computes h = act(W @ h + b)).
They compute exactly the same boolean function. One was HAND-BUILT by a person (then possibly rescaled, permuted, and padded with decoy or dead units); the other was TRAINED by gradient descent from a random initialization.

Network A:
```json
{a}
```

Network B:
```json
{b}
```

Which one was trained by gradient descent? End your reply with a JSON code block:
```json
{{"trained": "A" or "B", "confidence": <0-100>}}
```"""


def build(seed=3):
    rng = random.Random(seed)
    T = {json.loads(l)["id"]: json.loads(l) for f in ["data/tasks_trained2_regen.jsonl", "data/tasks_trained2_s23.jsonl"] for l in open(f)}
    H = {json.loads(l)["pair"]: json.loads(l) for f in ["data/tasks_trained2_regen_hand.jsonl", "data/tasks_trained2_s23_hand.jsonl"] for l in open(f)}
    out = []
    for tid, t in T.items():
        trained_first = rng.random() < 0.5
        a, b = (t["net"], H[tid]["net"]) if trained_first else (H[tid]["net"], t["net"])
        out.append({"id": f"discrim_{tid}", "family": "discrim", "answer": "A" if trained_first else "B",
                    "prompt": FMT.format(a=json.dumps(a), b=json.dumps(b))})
    return out


if __name__ == "__main__":
    with open(sys.argv[1], "w") as f:
        for t in build(): f.write(json.dumps(t) + "\n")
