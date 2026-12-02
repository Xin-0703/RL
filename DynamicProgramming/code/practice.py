"""配送实战：同步价值迭代与贪心路线。"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Programming"))
from delivery import Delivery, STATES, TERMINAL, GAMMA, outcomes, exact_values, evaluate, sample_action
from practice_support import arguments, save


def backup(state, values):
    return [sum(p * (r + (0 if done else GAMMA * values[ns]))
                for p, ns, r, done in outcomes(state, a)) for a in (0, 1)]


def sweep(old):
    # 整轮只读取 old，新值单独保存。
    return [max(backup(s, old)) for s in range(STATES)] + [0.0]


def run(args):
    values, curve = [0.0] * (STATES + 1), []
    result = {"stage": args.stage, "initial_values": values[:]}
    if args.stage == 1:
        return result, curve
    for iteration in range(1, (1 if args.stage == 2 else args.iterations) + 1):
        values = sweep(values)
        residual = max(abs(x-y) for x, y in zip(values, sweep(values)))
        curve.append({"iteration": iteration, "v0": values[0], "residual": residual})
        if residual < 1e-12:
            break
    result.update(values=values, residual=residual, sweeps=len(curve))
    if args.stage >= 4:
        actions = [max(range(2), key=lambda a: backup(s, values)[a]) for s in range(STATES)]
        policy = [[float(a == best) for a in (0, 1)] for best in actions]
        result.update(actions=actions, evaluation=evaluate(policy, seed=args.seed + 10000))
    return result, curve


if __name__ == "__main__":
    args = arguments("DynamicProgramming", 20)
    save(args, *run(args))
