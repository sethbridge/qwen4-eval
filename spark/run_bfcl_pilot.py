#!/usr/bin/env python3
"""BFCL v4 simple_python pilot subset runner.

Uses the official BFCL v4 data (gorilla repo). Scoring here is a simplified
exact-match (function name + each parameter within the ground-truth
possible-values list) — NOT the official BFCL AST scorer. Reported as a
pilot subset, never as an official BFCL score.

Endpoint: http://127.0.0.1:18765/v1/chat/completions on the Spark, key from
~/.config/qwen4-eval/api_key (never printed).
"""
import argparse
import json
import os
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

MODEL = "Qwen/Qwen4-35B-A3B-FP8"
BASE = "http://127.0.0.1:18765/v1"
RAW = "https://raw.githubusercontent.com/ShishirPatil/gorilla/main/berkeley-function-calling-leaderboard/bfcl_eval/data"
KEY = open(os.path.expanduser("~/.config/qwen4-eval/api_key")).read().strip()


def fetch_jsonl(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return [json.loads(l) for l in r.read().decode().splitlines() if l.strip()]


def norm(v):
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float)):
        return str(int(v)) if float(v).is_integer() else str(v)
    return str(v).strip()


def score(pred_name, pred_args, gt_list):
    """gt_list: [{func: {param: [possible values]}}]"""
    for gt in gt_list:
        (gfunc, gparams), = gt.items()
        if pred_name != gfunc:
            continue
        ok = True
        for param, possibles in gparams.items():
            if param not in pred_args:
                ok = False
                break
            if norm(pred_args[param]) not in {norm(x) for x in possibles}:
                ok = False
                break
        if ok:
            return True
    return False


def run_one(item, gt, max_tokens):
    funcs = item.get("function") or []
    tools = []
    for f in funcs:
        tools.append({"type": "function", "function": {
            "name": f["name"], "description": f.get("description", ""),
            "parameters": f.get("parameters", {})}})
    question = item["question"]
    msgs = [{"role": "user", "content": question}] if isinstance(question, str) \
        else [{"role": m["role"], "content": m["content"]} for m in question]
    payload = {"model": MODEL, "messages": msgs, "tools": tools,
               "temperature": 0, "max_tokens": max_tokens, "stream": False}
    req = urllib.request.Request(
        BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as resp:
        data = json.load(resp)
    dt = time.time() - t0
    ch = data["choices"][0]
    msg = ch["message"]
    calls = msg.get("tool_calls") or []
    pred_name, pred_args = None, {}
    if calls:
        fn = calls[0].get("function", {})
        pred_name = fn.get("name")
        try:
            pred_args = json.loads(fn.get("arguments") or "{}")
        except Exception:
            pred_args = {}
    return {"pred_name": pred_name, "pred_args": pred_args,
            "correct": bool(pred_name) and score(pred_name, pred_args, gt),
            "seconds": round(dt, 2), "finish_reason": ch.get("finish_reason"),
            "usage": data.get("usage", {}), "n_tool_calls": len(calls)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.expanduser("~/exports/evals/custom/bfcl_v4_simple_pilot.jsonl"))
    args = ap.parse_args()

    questions = fetch_jsonl(f"{RAW}/BFCL_v4_simple_python.json")
    answers = {a["id"]: a["ground_truth"]
               for a in fetch_jsonl(f"{RAW}/possible_answer/BFCL_v4_simple_python.json")}
    rng = random.Random(args.seed)
    rng.shuffle(questions)
    items = questions[:args.limit]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            try:
                r = json.loads(line)
                if not r.get("error"):
                    done.add(r["idx"])
            except Exception:
                pass
    todo = [(i, q) for i, q in enumerate(items) if i not in done]
    print(f"bfcl simple_python subset={len(items)} todo={len(todo)}", flush=True)
    with open(args.out, "a") as fh, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, q, answers[q["id"]], args.max_tokens): (i, q) for i, q in todo}
        for fut in as_completed(futs):
            i, q = futs[fut]
            try:
                r = fut.result()
                rec = {"bench": "bfcl_v4_simple_pilot", "idx": i, "id": q["id"], **r}
            except Exception as e:
                rec = {"bench": "bfcl_v4_simple_pilot", "idx": i, "id": q["id"],
                       "correct": False, "error": f"{type(e).__name__}: {e}"[:300]}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(json.dumps({k: rec.get(k) for k in ("idx", "id", "pred_name", "correct", "error") if k in rec}), flush=True)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
