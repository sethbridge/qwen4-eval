#!/usr/bin/env python3
"""Self-generated long-context needle tests (RULER-style, simplified).

Haystack text is generated locally (fresh random needles, so nothing is
memorized from public benchmark data). At each target length the runner
plants one or more needles at varied depths and asks for them verbatim.
Scoring is exact substring match (case-insensitive) on the model reply.

Runs on the Spark against http://127.0.0.1:18765/v1/chat/completions with
the key from ~/.config/qwen4-eval/api_key (never printed).
"""
import argparse
import json
import os
import random
import string
import time
import urllib.request

MODEL = "Qwen/Qwen4-35B-A3B-FP8"
WORDS = (
    "river mountain ledger harbor lantern meadow compass velvet quarry "
    "saddle timber mosaic fragment orbit pulsar cinder willow bastion"
).split()


def filler_text(rng, n_chars):
    chunks = []
    total = 0
    while total < n_chars:
        sentence = " ".join(rng.choice(WORDS) for _ in range(rng.randint(8, 16)))
        chunks.append(sentence + ".")
        total += len(sentence) + 1
    return " ".join(chunks)


def make_case(rng, target_tokens, n_needles, depth_frac):
    # ~4 chars/token is a rough planning number; the server-reported
    # prompt_tokens in the response is the ground truth recorded per case.
    haystack = filler_text(rng, target_tokens * 4)
    needles = []
    parts = [haystack]
    for i in range(n_needles):
        code = "".join(rng.choices(string.ascii_uppercase + string.digits, k=8))
        needle = f"The secret access code for vault {i + 1} is {code}."
        needles.append((i + 1, code))
        pos = int(len(haystack) * depth_frac[i % len(depth_frac)]) + i * 9973
        parts.insert(1, needle)
        haystack = haystack[:pos] + " " + needle + " " + haystack[pos:]
    if n_needles > 1:
        ask = " ".join(f"What is the secret access code for vault {v}?" for v, _ in needles)
        ask += " Answer with each code on its own line, in order."
    else:
        ask = "What is the secret access code for vault 1? Answer with only the code."
    prompt = f"Read the following text carefully.\n\n{haystack}\n\n{ask}"
    return prompt, needles


def chat(prompt, key, max_tokens=256):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:18765/v1/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as resp:
        data = json.load(resp)
    dt = time.time() - t0
    msg = data["choices"][0]["message"]
    text = msg.get("content") or msg.get("reasoning_content") or ""
    return text, data.get("usage", {}), dt, data["choices"][0].get("finish_reason")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="32768,131072")
    ap.add_argument("--cases-per-length", type=int, default=3)
    ap.add_argument("--needles", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--out", default=os.path.expanduser("~/exports/evals/longcontext/results.jsonl"))
    args = ap.parse_args()

    key = open(os.path.expanduser("~/.config/qwen4-eval/api_key")).read().strip()
    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    depths = [0.1, 0.5, 0.9]
    with open(args.out, "a") as fh:
        for target in [int(t) for t in args.tokens.split(",") if t.strip()]:
            for case in range(args.cases_per_length):
                prompt, needles = make_case(rng, target, args.needles, depths)
                try:
                    text, usage, dt, finish = chat(prompt, key)
                    hits = sum(1 for _, code in needles if code in text.upper())
                    rec = {
                        "target_tokens": target, "case": case, "needles": args.needles,
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "seconds": round(dt, 2), "finish_reason": finish,
                        "hits": hits, "of": len(needles), "pass": hits == len(needles),
                        "reply": text[:500],
                    }
                except Exception as e:  # keep going; record the failure mode
                    rec = {"target_tokens": target, "case": case, "needles": args.needles,
                           "error": f"{type(e).__name__}: {e}"[:300]}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(json.dumps(rec), flush=True)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
