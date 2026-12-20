#!/usr/bin/env python3
"""Summarize GuideLLM JSON outputs into a markdown table (stdout)."""
import json
import sys


def pick(metrics, section, stat):
    v = metrics.get(section, {}).get("successful", {})
    return v.get(stat) if isinstance(v, dict) else None


def fmt(x, nd=1):
    return "-" if x is None else str(round(x, nd))


def main():
    for path in sys.argv[1:]:
        d = json.load(open(path))
        print(f"## {path}")
        print("| streams | ok | err | incomplete | out tok/s | in tok/s | "
              "TTFT ms (med) | TPOT ms (med) | latency s (med) | out tok/req (med) |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for b in d["benchmarks"]:
            streams = b["config"]["strategy"]["streams"]
            m = b["metrics"]
            t = m["request_totals"]
            print("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                streams, t.get("successful"), t.get("errored"), t.get("incomplete"),
                fmt(pick(m, "output_tokens_per_second", "mean")),
                fmt(pick(m, "prompt_tokens_per_second", "mean")),
                fmt(pick(m, "time_to_first_token_ms", "median")),
                fmt(pick(m, "time_per_output_token_ms", "median"), 2),
                fmt(pick(m, "request_latency", "median"), 2),
                fmt(pick(m, "output_token_count", "median"), 0),
            ))


if __name__ == "__main__":
    main()
