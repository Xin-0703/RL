"""配送实战：完整回合首次访问 MC 预测。"""
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save


def collect(env, rng):
    state, trajectory = env.reset(), []
    for _ in range(STATES):
        action = rng.randrange(2)  # 固定均匀策略，不优化动作。
        ns, reward, done = env.step(action)
        trajectory.append((state, action, reward))
        if done:
            return trajectory
        state = ns
    raise RuntimeError("incomplete MC episode")


def update(trajectory, values, counts):
    returns, tail = [0.0] * len(trajectory), 0.0
    for t in reversed(range(len(trajectory))):
        tail = trajectory[t][2] + GAMMA * tail
        returns[t] = tail
    seen = set()
    for (state, _, _), total in zip(trajectory, returns):
        if state not in seen:
            seen.add(state)
            counts[state] += 1
            values[state] += (total - values[state]) / counts[state]
    return returns


def run(args):
    env, rng = Delivery(args.seed), random.Random(args.seed + 1)
    values, counts, curve = [0.0]*4, [0]*4, []
    first = collect(env, rng)
    result = {"stage": args.stage, "first_episode": first}
    if args.stage == 1:
        return result, curve
    reference = exact_values([[0.5, 0.5]]*STATES)[0]
    for i in range(1, (1 if args.stage == 2 else args.iterations) + 1):
        trajectory = first if i == 1 else collect(env, rng)
        totals = update(trajectory, values, counts)
        if i == 1:
            result["first_returns"] = totals
        if i == 1 or i % 100 == 0:
            curve.append({"episode": i, "v0": values[0],
                          "rmse": (sum((values[s]-reference[s])**2 for s in range(STATES))/STATES)**0.5})
    result.update(values=values, counts=counts)
    if args.stage >= 4:
        result.update(reference=reference, evaluation=evaluate([[0.5, 0.5]]*STATES, seed=args.seed+10000))
    return result, curve


if __name__ == "__main__":
    args = arguments("MonteCarlo", 20000)
    save(args, *run(args))
