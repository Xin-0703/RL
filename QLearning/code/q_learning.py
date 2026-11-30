"""表格 Q-learning 与 SARSA 对照，宝箱环境，Python 3.10+ 标准库。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path


def transition(state, action):
    if state not in (0, 1) or action not in (0, 1):
        raise ValueError("state/action must be 0 or 1")
    if state == 0 and action == 1:
        return 1, -1.0, False
    return 2, (3.0 if state == 0 else (8.0 if action == 0 else -4.0)), True


def epsilon_probabilities(row, epsilon):
    if not row or not 0 <= epsilon <= 1 or not all(math.isfinite(x) for x in row):
        raise ValueError("finite nonempty row and epsilon in [0,1] required")
    best = max(row)
    ties = [a for a, value in enumerate(row) if value == best]
    return [epsilon / len(row) + ((1 - epsilon) / len(ties) if a in ties else 0)
            for a in range(len(row))]


def choose_action(row, epsilon, rng):
    probabilities = epsilon_probabilities(row, epsilon)
    draw, cumulative = rng.random(), 0.0
    for action, probability in enumerate(probabilities):
        cumulative += probability
        if draw < cumulative:
            return action
    return len(probabilities) - 1


def q_target(reward, next_row, terminated, gamma):
    # 终止分支不访问 next_row；终点可以没有合法动作。
    return reward if terminated else reward + gamma * max(next_row)


def update(q, state, action, reward, next_state, terminated, gamma, alpha,
           method="qlearning", next_action=None):
    if method not in ("qlearning", "sarsa"):
        raise ValueError("unknown method")
    if terminated:
        target = reward
    elif method == "qlearning":
        target = q_target(reward, q[next_state], False, gamma)
    else:
        if next_action is None:
            raise ValueError("SARSA needs the actual next behavior action")
        target = reward + gamma * q[next_state][next_action]
    error = target - q[state][action]
    q[state][action] += alpha * error
    return target, error


def policy_value(q, epsilon, gamma):
    start, cave = (epsilon_probabilities(row, epsilon) for row in q)
    cave_value = 8 * cave[0] - 4 * cave[1]
    return 3 * start[0] + start[1] * (-1 + gamma * cave_value)


def evaluate(q, epsilon, gamma, episodes, seed):
    rng, total = random.Random(seed), 0.0
    for _ in range(episodes):
        state, discount = 0, 1.0
        for _ in range(2):
            action = choose_action(q[state], epsilon, rng)
            next_state, reward, terminated = transition(state, action)
            total += discount * reward
            if terminated:
                break
            state, discount = next_state, discount * gamma
    return total / episodes


def train(args):
    rng, q, counts, curve = random.Random(args.seed), [[0.0, 0.0] for _ in range(2)], [[0, 0] for _ in range(2)], []
    for episode in range(1, args.episodes + 1):
        state = 0
        action = choose_action(q[state], args.epsilon, rng)
        for _ in range(2):
            next_state, reward, terminated = transition(state, action)
            # SARSA 的下一动作必须是实际执行的行为动作，采样后贯穿下一步。
            next_action = (choose_action(q[next_state], args.epsilon, rng)
                           if not terminated else None)
            counts[state][action] += 1
            alpha = (1 / counts[state][action] if args.alpha_schedule == "visit"
                     else args.alpha)
            update(q, state, action, reward, next_state, terminated, args.gamma,
                   alpha, args.method, next_action)
            if terminated:
                break
            state, action = next_state, next_action
        if episode == 1 or episode % args.log_every == 0 or episode == args.episodes:
            curve.append({"episodes": episode,
                          "greedy_value": policy_value(q, 0.0, args.gamma),
                          "behavior_value": policy_value(q, args.epsilon, args.gamma),
                          **{f"q{s}{a}": q[s][a] for s in range(2) for a in range(2)}})
    optimal_q = [[3.0, -1 + args.gamma * 8], [8.0, -4.0]]
    return {"q": q, "counts": counts, "optimal_q_reference": optimal_q,
            "greedy_policy": [epsilon_probabilities(row, 0.0) for row in q],
            "analytic_greedy_value": policy_value(q, 0.0, args.gamma),
            "analytic_behavior_value": policy_value(q, args.epsilon, args.gamma),
            "greedy_evaluation": evaluate(q, 0.0, args.gamma, args.eval_episodes, args.seed + 10000),
            "behavior_evaluation": evaluate(q, args.epsilon, args.gamma, args.eval_episodes, args.seed + 20000)}, curve


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("qlearning", "sarsa"), default="qlearning")
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--alpha-schedule", choices=("constant", "visit"), default="constant")
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=5000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(args.episodes, args.eval_episodes, args.log_every) <= 0:
        parser.error("counts must be positive")
    for name in ("gamma", "epsilon", "alpha"):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 <= value <= 1 or (name == "alpha" and value == 0):
            parser.error(f"invalid {name}")
    if args.output is None:
        args.output = Path("runs/qlearning") / f"{args.method}_seed{args.seed}"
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
