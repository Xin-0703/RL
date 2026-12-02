"""实战共用的 CLI 与文件输出，不包含算法训练更新。"""
import argparse
import csv
import json
from pathlib import Path


def arguments(chapter, default_iterations):
    parser = argparse.ArgumentParser(description=f"{chapter} staged practical project")
    parser.add_argument("--stage", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=default_iterations)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.iterations <= 0:
        parser.error("iterations must be positive")
    if args.output is None:
        args.output = Path("runs/practice") / chapter / f"seed{args.seed}_stage{args.stage}"
    return args


def save(args, result, curve):
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in (("config", dict(vars(args), output=str(args.output))), ("result", result)):
        (args.output / f"{name}.json").write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if curve:
        with (args.output / "learning.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(curve[0]))
            writer.writeheader()
            writer.writerows(curve)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
