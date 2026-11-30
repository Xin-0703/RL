"""PPO-Clip 教学实现：表格二元 Actor、独立 V、完整回合 GAE、小批量多轮 SGD。

Python 3.10+ 标准库。宝箱与随机 bandit；不依赖其他章节。
Actor 按完整回合起点折扣目标保留 gamma**t，以回合数平均。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path


def sigmoid(theta):
    if not math.isfinite(theta):
        raise ValueError("logit must be finite")
    if theta >= 0:
        return 1 / (1 + math.exp(-theta))
    e = math.exp(theta)
    return e / (1 + e)


def log_probability(theta, action):
    if action not in (0, 1) or not math.isfinite(theta):
        raise ValueError("invalid action or logit")
    z = theta if action == 0 else -theta
    return -(max(z, 0) + math.log1p(math.exp(-abs(z))))


@dataclass(frozen=True)
class Step:
    state: int
    action: int
    reward: float
    next_state: int
    terminated: bool
    truncated: bool
    old_log_prob: float
    old_theta: float


@dataclass(frozen=True)
class Sample:
    state: int
    action: int
    old_log_prob: float
    old_theta: float
    advantage: float
    value_target: float
    time_weight: float


def sample_episode(env, theta, rng, greedy=False):
    if env not in ("treasure", "bandit"):
        raise ValueError("unknown environment")
    state, steps = 0, []
    for _ in range(2):
        p = sigmoid(theta[state])
        if greedy and p != 0.5:
            action = int(p > 0.5)
        else:
            action = int(rng.random() < p)
        if env == "bandit":
            reward, terminated = float(rng.random() < (0.2, 0.8)[action]), True
        elif state == 0:
            reward, terminated = (3.0, True) if action == 0 else (-1.0, False)
        else:
            reward, terminated = (8.0 if action == 0 else -4.0), True
        next_state = 0 if terminated else 1
        steps.append(Step(state, action, reward, next_state, terminated, False,
                          log_probability(theta[state], action), theta[state]))
        if terminated:
            return tuple(steps)
        state = next_state
    raise RuntimeError("toy episode did not terminate")


def gae(steps, old_values, gamma, gae_lambda):
    """可处理单条连续片段；真正终止不自举，截断自举但不跨边界串接。"""
    if not steps or not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("nonempty steps and gamma/lambda in [0,1] required")
    advantages, tail = [0.0] * len(steps), 0.0
    for t in range(len(steps) - 1, -1, -1):
        step = steps[t]
        next_value = 0.0 if step.terminated else old_values[step.next_state]
        delta = step.reward + gamma * next_value - old_values[step.state]
        continues = t + 1 < len(steps) and not (step.terminated or step.truncated)
        tail = delta + (gamma * gae_lambda * tail if continues else 0.0)
        advantages[t] = tail
    return advantages


def freeze_batch(episodes, old_values, gamma, gae_lambda):
    if not episodes:
        raise ValueError("nonempty batch required")
    samples = []
    for episode in episodes:
        advantages = gae(episode, old_values, gamma, gae_lambda)
        for t, (step, advantage) in enumerate(zip(episode, advantages)):
            samples.append(Sample(step.state, step.action, step.old_log_prob,
                                  step.old_theta, advantage,
                                  old_values[step.state] + advantage, gamma**t))
    return tuple(samples)


def clipped_term(ratio, advantage, clip_epsilon):
    """返回单样本最大化目标和 dL/d(log pi_new)；边界采用平台侧次梯度 0。"""
    if (not all(math.isfinite(x) for x in (ratio, advantage, clip_epsilon))
            or ratio <= 0 or not 0 < clip_epsilon < 1):
        raise ValueError("positive finite ratio and epsilon in (0,1) required")
    clipped = min(1 + clip_epsilon, max(1 - clip_epsilon, ratio))
    value = min(ratio * advantage, clipped * advantage)
    inactive = ((advantage >= 0 and ratio >= 1 + clip_epsilon)
                or (advantage < 0 and ratio <= 1 - clip_epsilon))
    return value, 0.0 if inactive else ratio * advantage


def actor_direction(samples, theta, batch_episodes, clip_epsilon, total_samples=None):
    """SGD 无偏缩放 N/(B*m)；全批时为 1/B。优势与分母均为旧快照。"""
    if not samples or batch_episodes < 1:
        raise ValueError("nonempty minibatch and positive episode count required")
    n = len(samples) if total_samples is None else total_samples
    if n < len(samples):
        raise ValueError("total_samples smaller than minibatch")
    scale = n / (batch_episodes * len(samples))
    objective, direction = 0.0, [0.0] * len(theta)
    for sample in samples:
        ratio = math.exp(log_probability(theta[sample.state], sample.action) - sample.old_log_prob)
        value, coefficient = clipped_term(ratio, sample.advantage, clip_epsilon)
        objective += scale * sample.time_weight * value
        direction[sample.state] += scale * sample.time_weight * coefficient * (
            sample.action - sigmoid(theta[sample.state]))
    return objective, direction


def critic_direction(samples, values):
    if not samples:
        raise ValueError("empty critic minibatch")
    loss, direction = 0.0, [0.0] * len(values)
    for sample in samples:
        error = sample.value_target - values[sample.state]
        loss += 0.5 * error**2 / len(samples)
        direction[sample.state] += error / len(samples)
    return loss, direction


def diagnostics(samples, theta, batch_episodes, clip_epsilon):
    objective, _ = actor_direction(samples, theta, batch_episodes, clip_epsilon)
    kl, outside, inactive, weight_sum = 0.0, 0, 0, sum(s.time_weight for s in samples)
    for sample in samples:
        p0 = sigmoid(sample.old_theta)
        state_kl = sum(prob * (log_probability(sample.old_theta, a)
                               - log_probability(theta[sample.state], a))
                       for a, prob in enumerate((1 - p0, p0)))
        kl += sample.time_weight * state_kl
        ratio = math.exp(log_probability(theta[sample.state], sample.action) - sample.old_log_prob)
        outside += int(ratio < 1 - clip_epsilon or ratio > 1 + clip_epsilon)
        inactive += int((sample.advantage > 0 and ratio >= 1 + clip_epsilon)
                        or (sample.advantage < 0 and ratio <= 1 - clip_epsilon))
    return {"surrogate": objective, "mean_kl": max(0.0, kl / weight_sum),
            "clip_fraction": outside / len(samples),
            "inactive_fraction": inactive / len(samples)}


def minibatches(samples, size, rng):
    indices = list(range(len(samples)))
    rng.shuffle(indices)
    for start in range(0, len(indices), size):
        yield tuple(samples[i] for i in indices[start:start + size])


def apply_direction(parameters, direction, learning_rate):
    result = [p + learning_rate * d for p, d in zip(parameters, direction)]
    if not all(math.isfinite(x) for x in result):
        raise FloatingPointError("nonfinite update; reduce learning rate")
    return result


def optimize_batch(samples, theta, values, batch_episodes, args, rng):
    theta, values = list(theta), list(values)
    actor_steps, stopped, epoch_count = 0, False, 0
    for _ in range(args.epochs):
        epoch_count += 1
        for mini in minibatches(samples, args.minibatch_size, rng):
            _, direction = actor_direction(mini, theta, batch_episodes,
                                            args.clip_epsilon, len(samples))
            theta = apply_direction(theta, direction, args.actor_lr)
            actor_steps += 1
            # 更新后检查完整动作分布 KL；超阈值停止后续 Actor 步，不回滚已应用步。
            kl = diagnostics(samples, theta, batch_episodes, args.clip_epsilon)["mean_kl"]
            if args.target_kl > 0 and kl > args.target_kl:
                stopped = True
                break
        if stopped:
            break
    # 与 Actor 独立的价值参数继续拟合固定 lambda-return 目标。
    for _ in range(args.critic_epochs):
        for mini in minibatches(samples, args.minibatch_size, rng):
            _, direction = critic_direction(mini, values)
            values = apply_direction(values, direction, args.critic_lr)
    info = diagnostics(samples, theta, batch_episodes, args.clip_epsilon)
    info.update(actor_steps=actor_steps, actor_epochs_started=epoch_count,
                early_stopped=stopped, critic_loss=critic_direction(samples, values)[0])
    return theta, values, info


def analytic_values(env, theta, gamma):
    if env == "bandit":
        return [0.2 + 0.6 * sigmoid(theta[0])]
    if env != "treasure":
        raise ValueError("unknown environment")
    p, q = sigmoid(theta[0]), 1 - sigmoid(theta[1])
    cave = 12 * q - 4
    return [3 * (1 - p) + p * (-1 + gamma * cave), cave]


def evaluate(env, theta, gamma, episodes, seed, greedy=False):
    rng, returns, discounted = random.Random(seed), [], []
    for _ in range(episodes):
        trajectory = sample_episode(env, theta, rng, greedy)
        returns.append(sum(s.reward for s in trajectory))
        discounted.append(sum(gamma**t * s.reward for t, s in enumerate(trajectory)))
    return {"return_mean": statistics.mean(returns),
            "discounted_return_mean": statistics.mean(discounted),
            "discounted_return_std": statistics.pstdev(discounted)}


def train(args):
    sampling_rng, optimization_rng = random.Random(args.seed), random.Random(args.seed + 1_000_000)
    theta = [0.0] * (2 if args.env == "treasure" else 1)
    values, completed, updates, curve = [0.0] * len(theta), 0, 0, []
    while completed < args.episodes:
        size = min(args.batch_size, args.episodes - completed)
        # 整批采样期间 Actor 与 Critic 均不更新。
        trajectories = tuple(sample_episode(args.env, theta, sampling_rng) for _ in range(size))
        samples = freeze_batch(trajectories, values, args.gamma, args.gae_lambda)
        theta, values, info = optimize_batch(samples, theta, values, size, args, optimization_rng)
        completed += size
        updates += 1
        exact = analytic_values(args.env, theta, args.gamma)
        curve.append({"episodes": completed, "updates": updates,
                      "analytic_objective": exact[0],
                      "p_start_action1": sigmoid(theta[0]), **info})
    exact = analytic_values(args.env, theta, args.gamma)
    return {"episodes": completed, "updates": updates, "theta": theta, "critic_values": values,
            "policy_probabilities": [[1 - sigmoid(t), sigmoid(t)] for t in theta],
            "analytic_policy_values": exact, "analytic_objective": exact[0],
            "analytic_optimal_value": 0.8 if args.env == "bandit" else max(3.0, -1 + args.gamma * 8),
            "stochastic_evaluation": evaluate(args.env, theta, args.gamma,
                                               args.eval_episodes, args.seed + 10000),
            "greedy_diagnostic": evaluate(args.env, theta, args.gamma,
                                          args.eval_episodes, args.seed + 20000, True)}, curve


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=("treasure", "bandit"), default="treasure")
    parser.add_argument("--episodes", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--minibatch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--critic-epochs", type=int, default=6)
    parser.add_argument("--actor-lr", type=float, default=0.1)
    parser.add_argument("--critic-lr", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--target-kl", type=float, default=0.02,
                        help="stop further actor steps after observed mean KL exceeds threshold; 0 disables")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=5000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(args.episodes, args.batch_size, args.minibatch_size, args.epochs,
           args.critic_epochs, args.eval_episodes) <= 0:
        parser.error("counts must be positive")
    for name in ("gamma", "gae_lambda"):
        if not math.isfinite(getattr(args, name)) or not 0 <= getattr(args, name) <= 1:
            parser.error(f"{name} must be finite and in [0,1]")
    if not math.isfinite(args.clip_epsilon) or not 0 < args.clip_epsilon < 1:
        parser.error("clip-epsilon must be in (0,1)")
    if not math.isfinite(args.target_kl) or args.target_kl < 0:
        parser.error("target-kl must be nonnegative and finite")
    if any(not math.isfinite(x) or x <= 0 for x in (args.actor_lr, args.critic_lr)):
        parser.error("learning rates must be positive and finite")
    if args.output is None:
        args.output = Path("runs") / "ppo" / f"{args.env}_seed{args.seed}_gamma{args.gamma:g}"
    return args


def main(argv=None):
    args = parse_args(argv)
    result, curve = train(args)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in (("config.json", dict(vars(args), output=str(args.output))),
                       ("result.json", result)):
        (args.output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                                  allow_nan=False) + "\n", encoding="utf-8")
    with (args.output / "learning.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curve[0]))
        writer.writeheader()
        writer.writerows(curve)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"Saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
