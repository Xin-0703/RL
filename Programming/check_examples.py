"""逐章运行从零示例及其数值断言；从任意工作目录均可调用。"""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-dqn", action="store_true", help="skip PyTorch example")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    chapters = ["MDP", "DynamicProgramming", "MonteCarlo", "TD", "QLearning",
                "DQN", "PolicyGradient", "ActorCritic", "TRPO", "PPO"]
    if args.skip_dqn:
        chapters.remove("DQN")
    for chapter in chapters:
        result = subprocess.run([sys.executable, str(root / chapter / "code/from_zero.py")],
                                cwd=root, capture_output=True, text=True, timeout=60)
        if result.returncode:
            print(f"FAIL: {chapter}\n{result.stdout}\n{result.stderr}")
            return 1
        print(f"PASS: {chapter}")
    print(f"Passed {len(chapters)} standalone examples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
