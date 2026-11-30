"""表格 TD(0) 固定策略预测；完整回合 MC 对照。Python 3.10+ 标准库。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path


class Treasure:
    def reset(self):
        self.state = 0
        return self.state

    def step(self, action):
        if action not in (0, 1) or self.state == 2:
            raise ValueError("legal action and nonterminal state required")
        if self.state == 0 and action == 1:
            self.state = 1
            return 1, -1.0, False
        reward = 3.0 if self.state == 0 else (8.0 if action == 0 else -4.0)
        self.state = 2
        return 2, reward, True


class RandomWalk:
    """1..5 是决策状态，0/6 终止，从 3 出发，仅进入 6 得 1。"""

    def reset(self):
        self.state = 3
        return self.state

    def step(self, action):
        if action not in (0, 1) or self.state in (0, 6):
            raise ValueError("legal action and nonterminal state required")
        self.state += 1 if action else -1
        return self.state, float(self.state == 6), self.state in (0, 6)


def td_target(reward, next_value, terminated, gamma):
    return reward if terminated else reward + gamma * next_value


def td_update(values, state, reward, next_state, terminated, gamma, alpha):
    # 先计算旧误差，再原地更新一个独立表格元素。
    target = td_target(reward, values[next_state], terminated, gamma)
    error = target - values[state]
    values[state] += alpha * error
    return target, error


def discounted_returns(rewards, gamma):
    totals, tail = [0.0] * len(rewards), 0.0
    for t in range(len(rewards) - 1, -1, -1):
        tail = rewards[t] + gamma * tail
        totals[t] = tail
    return totals


def mc_update(values, episode, gamma, alpha):
    """完整自然终止轨迹，每次访问按时间顺序做常数步长更新。"""
    if not episode or not episode[-1][4]:
        raise ValueError("MC needs a complete naturally terminated episode")
    totals = discounted_returns([step[2] for step in episode], gamma)
    for step, total in zip(episode, totals):
        state = step[0]
        values[state] += alpha * (total - values[state])


def analytic_values(env, gamma, p_cave=0.5, p_chest=0.5):
    if env == "treasure":
        cave = 12 * p_chest - 4
        return [3 * (1 - p_cave) + p_cave * (-1 + gamma * cave), cave, 0.0]
    # 解对称随机游走的三对角贝尔曼方程，不使用训练数据。
    diagonal, rhs = [1.0] * 5, [0.0] * 4 + [0.5]
    off = -gamma / 2
    for i in range(1, 5):
        factor = off / diagonal[i - 1]
        diagonal[i] -= factor * off
        rhs[i] -= factor * rhs[i - 1]
    result = [0.0] * 5
    for i in range(4, -1, -1):
        result[i] = (rhs[i] - (off * result[i + 1] if i < 4 else 0)) / diagonal[i]
    return [0.0, *result, 0.0]


def train(args):
    rng = random.Random(args.seed)
    env = Treasure() if args.env == "treasure" else RandomWalk()
    values = [0.0] * (3 if args.env == "treasure" else 7)
    counts = [0] * len(values)
    exact = analytic_values(args.env, args.gamma, args.p_cave, args.p_chest)
    active = [0, 1] if args.env == "treasure" else list(range(1, 6))
    curve = []
    for episode_number in range(1, args.episodes + 1):
        state, trajectory = env.reset(), []
        for _ in range(args.max_steps):
            if args.env == "treasure":
                probability = args.p_cave if state == 0 else 1 - args.p_chest
            else:
                probability = 0.5
            action = int(rng.random() < probability)
            next_state, reward, terminated = env.step(action)
            trajectory.append((state, action, reward, next_state, terminated))
            counts[state] += 1
            if args.method == "td":
                # 无需等本回合结束，下一动作也不依赖 V，固定策略始终不变。
                td_update(values, state, reward, next_state, terminated, args.gamma, args.alpha)
            state = next_state
            if terminated:
                break
        else:
            # 这是异常保护，不将缺失尾部当零；TD 已做的在线更新不会回滚。
            raise RuntimeError("max-steps reached; MC episode discarded, training not reported complete")
        if args.method == "mc":
            mc_update(values, trajectory, args.gamma, args.alpha)
        if episode_number == 1 or episode_number % args.log_every == 0 or episode_number == args.episodes:
            rmse = math.sqrt(sum((values[s] - exact[s])**2 for s in active) / len(active))
            curve.append({"episodes": episode_number, "rmse": rmse,
                          **{f"v{s}": values[s] for s in active}})
    return {"values": values, "analytic_policy_values": exact,
            "counts": counts, "rmse": curve[-1]["rmse"],
            "policy": {"p_cave": args.p_cave, "p_chest": args.p_chest}
                       if args.env == "treasure" else "uniform random"}, curve


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=("treasure", "walk"), default="treasure")
    parser.add_argument("--method", choices=("td", "mc"), default="td")
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--alpha", type=float, default=0.02)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--p-cave", type=float, default=0.5)
    parser.add_argument("--p-chest", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(args.episodes, args.max_steps, args.log_every) <= 0:
        parser.error("counts must be positive")
    for name in ("gamma", "p_cave", "p_chest"):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 <= value <= 1:
            parser.error(f"{name} must be in [0,1]")
    if not math.isfinite(args.alpha) or not 0 < args.alpha <= 1:
        parser.error("alpha must be in (0,1]")
    if args.output is None:
        args.output = Path("runs/td") / f"{args.env}_{args.method}_seed{args.seed}"
    return args


def main(argv=None):
    args = parse_args(argv)
    result, curve = train(args)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, data in (("config.json", dict(vars(args), output=str(args.output))),
                           ("result.json", result)):
        (args.output / filename).write_text(json.dumps(data, ensure_ascii=False,
            indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.output / "learning.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curve[0]))
        writer.writeheader()
        writer.writerows(curve)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
