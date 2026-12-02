"""配送方式选择实战：精确期望上下文 bandit 的多轮 TRPO。"""
import random
from trpo_demo import Problem, sigmoid, objective, trpo_step
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save


def make_problem():
    # 普通/加急/夜间订单；动作 0 普通配送，动作 1 专线配送。
    return Problem((0.5, 0.3, 0.2), ((1.0, 3.0), (2.0, -1.0), (0.0, 4.0)))


def evaluate_contexts(problem, theta, seed):
    rng, totals = random.Random(seed), []
    for _ in range(5000):
        context = rng.choices(range(3), weights=problem.weights)[0]
        action = int(rng.random() < sigmoid(theta[context]))
        totals.append(problem.rewards[context][action])
    mean = sum(totals)/len(totals)
    variance = sum((x-mean)**2 for x in totals)/(len(totals)-1)
    return {"sampled_return": mean, "standard_error": (variance/len(totals))**0.5,
            "exact_return": objective(problem, theta)}


def run(args):
    problem, theta, curve = make_problem(), [0.0]*3, []
    result = {"stage": args.stage, "weights": problem.weights, "rewards": problem.rewards}
    if args.stage == 1:
        result["initial_return"] = objective(problem, theta)
        return result, curve
    for i in range(1, (1 if args.stage == 2 else args.iterations)+1):
        old = theta[:]
        theta, info = trpo_step(problem, old, delta=0.01, damping=0.001)
        if i == 1:
            result["first_line_search"] = info
        curve.append({"iteration": i, "exact_return": objective(problem, theta),
                      "kl": info["kl"], "fraction": info["fraction"], "accepted": info["accepted"]})
    result.update(theta=theta, policy=[[1-sigmoid(t), sigmoid(t)] for t in theta])
    if args.stage >= 4:
        result.update(optimal_return=sum(w*max(r) for w, r in zip(problem.weights, problem.rewards)),
                      evaluation=evaluate_contexts(problem, theta, args.seed+10000))
    return result, curve


if __name__ == "__main__":
    args = arguments("TRPO", 25)
    save(args, *run(args))
