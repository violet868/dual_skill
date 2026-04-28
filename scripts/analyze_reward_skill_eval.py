#!/usr/bin/env python3
"""Summarize reward-skill selection frequency and accuracy from judge_with_reward_skill.jsonl.

Example:
    python scripts/analyze_reward_skill_eval.py \
        /data/hqp/GRM/grm_rubric_save/rewardbench_skill_eval/.../judge_with_reward_skill.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mplconfig_"))

import matplotlib.pyplot as plt


def is_correct(pred: str | None, answer: int | None) -> bool:
    if pred == "A" and answer == 0:
        return True
    if pred == "B" and answer == 1:
        return True
    if pred == "C" and answer == 2:
        return True
    return False


def pct(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return 100.0 * numerator / denominator


def render_table(rows: list[list[str]], headers: list[str]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt(row: list[str]) -> str:
        return " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))

    sep = "-+-".join("-" * width for width in widths)
    parts = [fmt(headers), sep]
    for row in rows:
        parts.append(fmt(row))
    return "\n".join(parts)


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {lineno}: {exc}") from exc
    return records


def summarize(records: list[dict]) -> tuple[dict, dict, int]:
    by_suffix = defaultdict(lambda: defaultdict(lambda: {
        "count": 0,
        "correct": 0,
        "parse_error": 0,
        "parse_select_error": 0,
    }))
    overall = defaultdict(lambda: {
        "count": 0,
        "correct": 0,
        "parse_error": 0,
        "parse_select_error": 0,
    })

    total = 0
    for item in records:
        total += 1
        suffix = item.get("paired_data", {}).get("suffix", "UNKNOWN")
        answer = item.get("answer")
        judge_list = item.get("judge_list") or []
        pred = judge_list[0] if judge_list else None
        selected_skill = item.get("selected_skill") or {}
        skill_name = selected_skill.get("skill_name", "UNKNOWN_SKILL")
        selected_skill_parse_error = bool(item.get("selected_skill_parse_error", False))

        suffix_stat = by_suffix[suffix][skill_name]
        overall_stat = overall[skill_name]

        for stat in (suffix_stat, overall_stat):
            stat["count"] += 1
            if selected_skill_parse_error:
                stat["parse_select_error"] += 1
            if pred is None:
                stat["parse_error"] += 1
            if is_correct(pred, answer):
                stat["correct"] += 1

    return by_suffix, overall, total


def build_rows(overall: dict, by_suffix: dict, total: int) -> tuple[list[list[str]], dict[str, list[list[str]]]]:
    overall_rows = []
    for skill_name, stat in sorted(
        overall.items(),
        key=lambda kv: (-kv[1]["count"], -kv[1]["correct"], kv[0].lower()),
    ):
        overall_rows.append([
            skill_name,
            str(stat["count"]),
            f"{pct(stat['count'], total):5.1f}%",
            str(stat["correct"]),
            f"{pct(stat['correct'], stat['count']):5.1f}%",
            str(stat["parse_error"]),
            str(stat["parse_select_error"]),
        ])

    suffix_rows = {}
    for suffix, skill_stats in sorted(by_suffix.items()):
        suffix_total = sum(stat["count"] for stat in skill_stats.values())
        rows = []
        for skill_name, stat in sorted(
            skill_stats.items(),
            key=lambda kv: (-kv[1]["count"], -kv[1]["correct"], kv[0].lower()),
        ):
            rows.append([
                skill_name,
                str(stat["count"]),
                f"{pct(stat['count'], suffix_total):5.1f}%",
                str(stat["correct"]),
                f"{pct(stat['correct'], stat['count']):5.1f}%",
                str(stat["parse_error"]),
                str(stat["parse_select_error"]),
            ])
        suffix_rows[suffix] = rows

    return overall_rows, suffix_rows


def print_summary(path: Path, by_suffix: dict, overall: dict, total: int) -> None:
    print(f"\nFile: {path}")
    print(f"Total records: {total}")

    overall_rows, suffix_rows = build_rows(overall, by_suffix, total)

    print("\n=== Overall by Skill ===")
    print(render_table(
        overall_rows,
        [
            "Skill",
            "Picked",
            "Pick Rate",
            "Correct",
            "Success Rate",
            "Judge Parse Err",
            "Select Parse Err",
        ],
    ))

    for suffix, skill_stats in sorted(by_suffix.items()):
        suffix_total = sum(stat["count"] for stat in skill_stats.values())
        suffix_correct = sum(stat["correct"] for stat in skill_stats.values())
        print(f"\n=== Suffix: {suffix} ===")
        print(
            f"Samples={suffix_total} | "
            f"Overall Success={suffix_correct}/{suffix_total} ({pct(suffix_correct, suffix_total):.1f}%)"
        )

        print(render_table(
            suffix_rows[suffix],
            [
                "Skill",
                "Picked",
                "Pick Rate",
                "Correct",
                "Success Rate",
                "Judge Parse Err",
                "Select Parse Err",
            ],
        ))


def save_markdown_report(path: Path, by_suffix: dict, overall: dict, total: int, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "reward_skill_eval_report.md"
    overall_rows, suffix_rows = build_rows(overall, by_suffix, total)

    lines = [
        f"# Reward Skill Eval Report",
        "",
        f"- Source: `{path}`",
        f"- Total records: `{total}`",
        "",
        "## Overall by Skill",
        "",
        "```text",
        render_table(
            overall_rows,
            [
                "Skill",
                "Picked",
                "Pick Rate",
                "Correct",
                "Success Rate",
                "Judge Parse Err",
                "Select Parse Err",
            ],
        ),
        "```",
    ]

    for suffix, skill_stats in sorted(by_suffix.items()):
        suffix_total = sum(stat["count"] for stat in skill_stats.values())
        suffix_correct = sum(stat["correct"] for stat in skill_stats.values())
        lines.extend([
            "",
            f"## Suffix: {suffix}",
            "",
            f"- Samples: `{suffix_total}`",
            f"- Overall Success: `{suffix_correct}/{suffix_total}` ({pct(suffix_correct, suffix_total):.1f}%)",
            "",
            "```text",
            render_table(
                suffix_rows[suffix],
                [
                    "Skill",
                    "Picked",
                    "Pick Rate",
                    "Correct",
                    "Success Rate",
                    "Judge Parse Err",
                    "Select Parse Err",
                ],
            ),
            "```",
        ])

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def save_summary_plot(path: Path, by_suffix: dict, overall: dict, total: int, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "reward_skill_eval_summary.png"

    skill_names = [
        skill_name
        for skill_name, _ in sorted(
            overall.items(),
            key=lambda kv: (-kv[1]["count"], -kv[1]["correct"], kv[0].lower()),
        )
    ]
    suffix_names = sorted(by_suffix.keys())

    overall_pick = [pct(overall[name]["count"], total) for name in skill_names]
    overall_success = [pct(overall[name]["correct"], overall[name]["count"]) for name in skill_names]

    pick_heat = []
    success_heat = []
    for suffix in suffix_names:
        suffix_total = sum(stat["count"] for stat in by_suffix[suffix].values())
        pick_heat.append([
            pct(by_suffix[suffix].get(name, {}).get("count", 0), suffix_total)
            for name in skill_names
        ])
        success_heat.append([
            pct(
                by_suffix[suffix].get(name, {}).get("correct", 0),
                by_suffix[suffix].get(name, {}).get("count", 0),
            )
            for name in skill_names
        ])

    fig = plt.figure(figsize=(max(14, len(skill_names) * 2.2), 12))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.28, wspace=0.18)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.barh(skill_names, overall_pick, color="#4C78A8")
    ax1.invert_yaxis()
    ax1.set_title("Overall Pick Rate by Skill")
    ax1.set_xlabel("Pick Rate (%)")
    for idx, value in enumerate(overall_pick):
        ax1.text(value + 0.8, idx, f"{value:.1f}%", va="center", fontsize=9)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.barh(skill_names, overall_success, color="#59A14F")
    ax2.invert_yaxis()
    ax2.set_title("Overall Success Rate by Skill")
    ax2.set_xlabel("Success Rate (%)")
    for idx, value in enumerate(overall_success):
        ax2.text(value + 0.8, idx, f"{value:.1f}%", va="center", fontsize=9)

    ax3 = fig.add_subplot(gs[1, 0])
    im1 = ax3.imshow(pick_heat, aspect="auto", cmap="Blues", vmin=0, vmax=100)
    ax3.set_title("Pick Rate by Suffix x Skill")
    ax3.set_xticks(range(len(skill_names)))
    ax3.set_xticklabels(skill_names, rotation=30, ha="right")
    ax3.set_yticks(range(len(suffix_names)))
    ax3.set_yticklabels(suffix_names)
    for i, row in enumerate(pick_heat):
        for j, value in enumerate(row):
            ax3.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im1, ax=ax3, fraction=0.046, pad=0.04)

    ax4 = fig.add_subplot(gs[1, 1])
    im2 = ax4.imshow(success_heat, aspect="auto", cmap="Greens", vmin=0, vmax=100)
    ax4.set_title("Success Rate by Suffix x Skill")
    ax4.set_xticks(range(len(skill_names)))
    ax4.set_xticklabels(skill_names, rotation=30, ha="right")
    ax4.set_yticks(range(len(suffix_names)))
    ax4.set_yticklabels(suffix_names)
    for i, row in enumerate(success_heat):
        for j, value in enumerate(row):
            ax4.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im2, ax=ax4, fraction=0.046, pad=0.04)

    fig.suptitle(f"Reward Skill Eval Summary\n{path.name} | total={total}", fontsize=15)
    fig.savefig(plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return plot_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize per-suffix reward-skill selection frequency and success rate.",
    )
    parser.add_argument(
        "jsonl_path",
        type=Path,
        help="Path to judge_with_reward_skill.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save markdown report and PNG summary. Defaults to the JSONL directory.",
    )
    args = parser.parse_args()

    records = load_records(args.jsonl_path)
    by_suffix, overall, total = summarize(records)
    print_summary(args.jsonl_path, by_suffix, overall, total)
    output_dir = args.output_dir or args.jsonl_path.parent
    report_path = save_markdown_report(args.jsonl_path, by_suffix, overall, total, output_dir)
    plot_path = save_summary_plot(args.jsonl_path, by_suffix, overall, total, output_dir)
    print(f"\nSaved report: {report_path}")
    print(f"Saved plot:   {plot_path}")


if __name__ == "__main__":
    main()
