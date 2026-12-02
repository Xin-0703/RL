"""运行每章四个实战阶段，核对产物、数值不变量和独立种子结果。"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = ["MDP", "DynamicProgramming", "MonteCarlo", "TD", "QLearning", "DQN",
            "PolicyGradient", "ActorCritic", "TRPO", "PPO"]


def check_result(chapter, result, output):
    if chapter in ("MonteCarlo", "TD"):
        rmse = (sum((v-r)**2 for v, r in zip(result["values"][:3], result["reference"][:3]))/3)**0.5
        assert rmse < 0.25, (chapter, rmse)
    if chapter == "DynamicProgramming":
        assert result["residual"] < 1e-10
    if chapter in ("QLearning", "DQN"):
        assert all(row[1] > row[0] for row in result["q"]), result["q"]
    if chapter == "DQN":
        assert result["updates"] > 0 and (output/"model.pt").stat().st_size > 0
    if chapter in ("PolicyGradient", "ActorCritic", "PPO"):
        assert result["evaluation"]["exact_return"] > 1.8, result["policy"]
    if chapter == "TRPO":
        assert result["evaluation"]["exact_return"] > 2.8
        assert all(len(row) == 2 for row in result["policy"])
    evaluation = result["evaluation"]
    assert abs(evaluation["sampled_return"]-evaluation["exact_return"]) < 6*evaluation["standard_error"] + 1e-10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-dqn", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--stages", type=int, nargs="+", choices=(1, 2, 3, 4), default=[1, 2, 3, 4])
    args = parser.parse_args()
    chapters = [c for c in CHAPTERS if not (args.skip_dqn and c == "DQN")]
    count = 0
    for chapter in chapters:
        for seed in args.seeds:
            for stage in args.stages:
                output = ROOT/"runs/practice_checks"/chapter/f"seed{seed}_stage{stage}"
                proc = subprocess.run([sys.executable, str(ROOT/chapter/"code/practice.py"),
                    "--seed", str(seed), "--stage", str(stage), "--output", str(output)],
                    cwd=ROOT, capture_output=True, text=True, timeout=120)
                if proc.returncode:
                    print(proc.stdout, proc.stderr)
                    return 1
                result = json.loads((output/"result.json").read_text(encoding="utf-8"))
                config = json.loads((output/"config.json").read_text(encoding="utf-8"))
                assert result["stage"] == stage and config["seed"] == seed
                if stage >= 2 and chapter != "MDP":
                    with (output/"learning.csv").open(encoding="utf-8", newline="") as stream:
                        rows = list(csv.DictReader(stream))
                    assert rows, (chapter, "empty learning curve")
                    if chapter == "TRPO":
                        assert all(float(row["kl"]) <= 0.01 + 1e-12 for row in rows)
                if stage == 4:
                    check_result(chapter, result, output)
                count += 1
            print(f"PASS {chapter} seed={seed} stages={args.stages}", flush=True)
    print(f"Passed {count} practical runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
