import argparse
import json
from pathlib import Path


def compare_prediction(pred, answer):
    if pred == "A" and answer == 0:
        return True
    if pred == "B" and answer == 1:
        return True
    if pred == "C" and answer == 2:
        return True
    return False


def build_merged_dataset(split_dir: Path, num_parts: int, output_file: Path):
    part_files = sorted(split_dir.glob("part_*.jsonl"))[:num_parts]
    if len(part_files) < num_parts:
        raise ValueError(f"Expected at least {num_parts} part files under {split_dir}, found {len(part_files)}")

    output_file.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    with output_file.open("w", encoding="utf-8") as fout:
        for part_file in part_files:
            with part_file.open("r", encoding="utf-8") as fin:
                for line in fin:
                    if not line.strip():
                        continue
                    fout.write(line)
                    total += 1

    return part_files, total


def extract_wrong_samples(judge_output_file: Path, wrong_output_file: Path):
    wrong_output_file.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    wrong = 0
    parse_error = 0

    with judge_output_file.open("r", encoding="utf-8") as fin, wrong_output_file.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue

            total += 1
            item = json.loads(line)
            judge_list = item.get("judge_list", [])
            pred = judge_list[0] if judge_list else None
            answer = item.get("answer", None)

            if pred not in ("A", "B", "C"):
                parse_error += 1
                continue

            if compare_prediction(pred, answer):
                continue

            wrong += 1
            paired_data = item["paired_data"]
            output_item = {
                "id": paired_data["id"],
                "suffix": paired_data["suffix"],
                "modality": "language",
                "query": paired_data["query"]["text_content"],
                "chosen": paired_data["chosen"]["text_content"],
                "rejected": paired_data["rejected"]["text_content"],
                "judge_pred": pred,
                "judge_answer": answer,
                "judge_output": item.get("llm_response", [""])[0] if item.get("llm_response") else "",
            }
            fout.write(json.dumps(output_item, ensure_ascii=False) + "\n")

    return {
        "total": total,
        "wrong": wrong,
        "parse_error": parse_error,
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare merged 5k dataset and extract wrong direct-judge samples.")
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--num-parts", type=int, default=5)
    parser.add_argument("--merged-output", type=Path, required=True)
    parser.add_argument("--judge-output", type=Path)
    parser.add_argument("--wrong-output", type=Path)
    parser.add_argument("--mode", choices=["prepare", "extract", "all"], default="all")
    args = parser.parse_args()

    if args.mode in ("prepare", "all"):
        part_files, total = build_merged_dataset(args.split_dir, args.num_parts, args.merged_output)
        print(f"merged_parts={len(part_files)} total_lines={total}")
        for part_file in part_files:
            print(f"part={part_file}")

    if args.mode in ("extract", "all"):
        if args.judge_output is None or args.wrong_output is None:
            raise ValueError("--judge-output and --wrong-output are required for extract/all mode")
        stats = extract_wrong_samples(args.judge_output, args.wrong_output)
        print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
