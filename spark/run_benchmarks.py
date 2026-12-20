#!/usr/bin/env python3
"""Generative benchmark runners for the Spark Qwen4 endpoint.

Protocols (recorded per result):
  chat  - POST /v1/chat/completions, temperature 0, \\boxed{} extraction
  ll    - POST /v1/completions, score each " (X)" continuation by summed
          generated-token logprobs (lm_eval/HF-leaderboard style)

Datasets:
  gpqa      hendrydong/gpqa_diamond_mc (public mirror of GPQA Diamond;
            official Idavidrein/gpqa is gated and no HF token is available)
  mmlu_pro  TIGER-Lab/MMLU-Pro test split (stratified subset by category)
  aime25    math-ai/aime25 test split

Concurrency 4 matches the endpoint's max-num-seqs. Results append to a
JSONL file and already-recorded indices are skipped on rerun (resumable).

Key is read from ~/.config/qwen4-eval/api_key on the Spark; never printed.
"""
import argparse
import json
import os
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

MODEL = "Qwen/Qwen4-35B-A3B-FP8"
BASE = "http://127.0.0.1:18765/v1"
KEY = open(os.path.expanduser("~/.config/qwen4-eval/api_key")).read().strip()


def post(path, payload, timeout=3600):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp), time.time() - t0


def chat(prompt, max_tokens, reasoning_effort=None):
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "max_tokens": max_tokens, "stream": False}
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    data, dt = post("/chat/completions", payload)
    ch = data["choices"][0]
    msg = ch["message"]
    return (msg.get("content") or ""), data.get("usage", {}), dt, ch.get("finish_reason")


def ll_score(prompt, continuation):
    payload = {"model": MODEL, "prompt": prompt, "temperature": 0,
               "max_tokens": 4, "logprobs": 20, "stream": False}
    data, dt = post("/completions", payload)
    lp = data["choices"][0].get("logprobs") or {}
    vals = [v for v in (lp.get("token_logprobs") or []) if v is not None]
    return (sum(vals) if vals else float("-inf")), dt


def extract_boxed(text):
    m = re.findall(r"\\boxed\{([^{}]+)\}", text or "")
    return m[-1].strip() if m else None


def extract_letter(text, letters):
    boxed = extract_boxed(text)
    if boxed and boxed.upper()[:1] in letters:
        return boxed.upper()[:1]
    m = re.findall(r"(?i)\banswer\s*(?:is|:)\s*\(?([A-J])\b", text or "")
    if m:
        return m[-1].upper()
    return None


def load_gpqa():
    from datasets import load_dataset
    ds = load_dataset("hendrydong/gpqa_diamond_mc", split="test")
    out = []
    for i, r in enumerate(ds):
        letters = re.findall(r"\(([A-Z])\)", r["problem"])
        out.append({"idx": i, "prompt": r["problem"], "letters": letters,
                    "answer": (extract_boxed(r["solution"]) or "").upper(),
                    "category": r.get("domain", "")})
    return out


def load_mmlu_pro(limit, seed=42):
    from datasets import load_dataset
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat = {}
    for i, r in enumerate(ds):
        by_cat.setdefault(r["category"], []).append(i)
    rng = random.Random(seed)
    picked = []
    cats = sorted(by_cat)
    per = max(1, limit // max(1, len(cats)))
    for c in cats:
        idxs = by_cat[c][:]
        rng.shuffle(idxs)
        picked.extend(idxs[:per])
    rng.shuffle(picked)
    out = []
    letters = [chr(ord("A") + k) for k in range(10)]
    for i in picked[:limit]:
        r = ds[i]
        opts = "\n".join(f"({L}) {o}" for L, o in zip(letters, r["options"]))
        prompt = (f"{r['question']}\n{opts}\nPlease write your final answer in the "
                  f"form of \\boxed{{X}} where X is the correct letter.")
        out.append({"idx": i, "prompt": prompt, "letters": letters,
                    "answer": str(r["answer"]).upper(), "category": r["category"]})
    return out


def load_aime25():
    from datasets import load_dataset
    ds = load_dataset("math-ai/aime25", split="test")
    out = []
    for i, r in enumerate(ds):
        q = r.get("problem") or r.get("question") or ""
        ans = str(r.get("answer", "")).strip()
        prompt = (q + "\nPlease write your final answer in the form of "
                      "\\boxed{NUMBER}.")
        out.append({"idx": i, "prompt": prompt, "letters": [], "answer": ans,
                    "category": "aime25"})
    return out


LOADERS = {"gpqa": lambda a: load_gpqa(), "mmlu_pro": load_mmlu_pro,
           "aime25": lambda a: load_aime25()}


def run_one(item, mode, max_tokens, reasoning_effort):
    prompt = item["prompt"]
    if mode == "ll" and item["letters"]:
        base_prompt = prompt.rsplit("Please write", 1)[0].rstrip() + "\nAnswer:"
        scores = {}
        t0 = time.time()
        for L in item["letters"]:
            scores[L], _ = ll_score(base_prompt, f" ({L})")
        pred = max(scores, key=scores.get) if scores else None
        return {"pred": pred, "scores": {k: round(v, 3) for k, v in scores.items()},
                "seconds": round(time.time() - t0, 2), "finish_reason": "ll",
                "usage": {}, "reply": ""}
    text, usage, dt, finish = chat(prompt, max_tokens, reasoning_effort)
    if item["letters"]:
        pred = extract_letter(text, item["letters"])
    else:
        pred = extract_boxed(text)
    return {"pred": pred, "seconds": round(dt, 2), "finish_reason": finish,
            "usage": usage, "reply": (text or "")[-1000:]}


def probe():
    txt, usage, dt, fin = chat("What is 2+2? Answer with only the number.", 64)
    print("CHAT:", repr(txt[:200]), usage, round(dt, 2), fin)
    try:
        txt, usage, dt, fin = chat("What is 2+2? Answer with only the number.", 512,
                                   reasoning_effort="low")
        print("CHAT reasoning_effort=low:", repr(txt[:200]), usage, round(dt, 2), fin)
    except Exception as e:
        print("CHAT reasoning_effort=low FAIL:", type(e).__name__, str(e)[:200])
    try:
        s, dt = ll_score("What is 2+2? Answer:", " 4")
        print("LL score(' 4'):", round(s, 3), round(dt, 2))
        s, dt = ll_score("What is 2+2? Answer:", " 5")
        print("LL score(' 5'):", round(s, 3), round(dt, 2))
    except Exception as e:
        print("LL FAIL:", type(e).__name__, str(e)[:300])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench", choices=list(LOADERS) + ["probe"])
    ap.add_argument("--limit", type=int, default=0, help="0 = all (mmlu_pro: subset size)")
    ap.add_argument("--mode", choices=["chat", "ll"], default="chat")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.bench == "probe":
        probe()
        return
    items = LOADERS[args.bench](args) if args.bench == "mmlu_pro" else LOADERS[args.bench](args)
    if args.limit and args.bench != "mmlu_pro":
        items = items[:args.limit]
    out = args.out or os.path.expanduser(f"~/exports/evals/custom/{args.bench}_{args.mode}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        for line in open(out):
            try:
                done.add(json.loads(line)["idx"])
            except Exception:
                pass
    todo = [it for it in items if it["idx"] not in done]
    print(f"{args.bench} mode={args.mode} total={len(items)} todo={len(todo)} out={out}", flush=True)
    correct = 0
    with open(out, "a") as fh, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, it, args.mode, args.max_tokens, args.reasoning_effort): it
                for it in todo}
        for fut in as_completed(futs):
            it = futs[fut]
            try:
                r = fut.result()
                ok = (r["pred"] is not None and str(r["pred"]).upper() == str(it["answer"]).upper())
                rec = {"bench": args.bench, "idx": it["idx"], "category": it.get("category", ""),
                       "answer": it["answer"], "correct": bool(ok), **r}
            except Exception as e:
                rec = {"bench": args.bench, "idx": it["idx"], "category": it.get("category", ""),
                       "answer": it["answer"], "correct": False,
                       "error": f"{type(e).__name__}: {e}"[:400]}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if rec.get("correct"):
                correct += 1
            print(json.dumps({k: rec.get(k) for k in
                              ("bench", "idx", "answer", "pred", "correct",
                               "finish_reason", "error") if k in rec}), flush=True)
    print(f"done this run correct={correct}/{len(todo)} file={out}")


if __name__ == "__main__":
    main()
