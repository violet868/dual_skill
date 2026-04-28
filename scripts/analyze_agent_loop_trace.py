#!/usr/bin/env python
import argparse
import json
from collections import defaultdict


def iter_traces(path):
    with open(path, "r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            item = json.loads(line)
            for trace_group in item.get("interaction_trace", []):
                for trace in trace_group:
                    yield trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl_file")
    args = parser.parse_args()

    stats = defaultdict(lambda: {"count": 0, "total": 0.0, "max": 0.0})
    action_stats = defaultdict(lambda: {"count": 0, "total": 0.0, "max": 0.0})

    for trace in iter_traces(args.jsonl_file):
        duration = float(trace.get("duration_sec") or 0.0)
        stage = trace.get("stage", "unknown")
        action = trace.get("action", "unknown")

        stats[stage]["count"] += 1
        stats[stage]["total"] += duration
        stats[stage]["max"] = max(stats[stage]["max"], duration)

        action_stats[action]["count"] += 1
        action_stats[action]["total"] += duration
        action_stats[action]["max"] = max(action_stats[action]["max"], duration)

    print("By stage:")
    for stage, item in sorted(stats.items(), key=lambda x: x[1]["total"], reverse=True):
        avg = item["total"] / item["count"] if item["count"] else 0.0
        print(
            f"{stage}\tcount={item['count']}\tavg={avg:.3f}s\t"
            f"total={item['total']:.3f}s\tmax={item['max']:.3f}s"
        )

    print("\nBy action:")
    for action, item in sorted(action_stats.items(), key=lambda x: x[1]["total"], reverse=True):
        avg = item["total"] / item["count"] if item["count"] else 0.0
        print(
            f"{action}\tcount={item['count']}\tavg={avg:.3f}s\t"
            f"total={item['total']:.3f}s\tmax={item['max']:.3f}s"
        )


if __name__ == "__main__":
    main()
